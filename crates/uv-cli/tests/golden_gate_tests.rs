//! UV2-08: golden gate of 100 queries on the CI.
//!
//! This is a **hermetic, synthetic** gate: it never loads ONNX weights. It indexes a deterministic
//! 60-asset catalog with the deterministic offline embedder (the same fallback used by the other
//! search tests), runs 100 queries through the real [`SearchRuntime`] with known relevance derived
//! from the synthetic captions/tags, and compares the current top-10 against the committed
//! `fixtures/golden_top10.json` snapshot.
//!
//! It is a normal workspace integration test, so `cargo xtask ci`
//! (`cargo test --workspace --lib --tests`) executes it.
//!
//! The gate fails when:
//!
//! - `Recall@10 < 0.90` (quality floor); or
//! - more than 2% of the queries lose the golden top-1 or drop a golden top-3 asset (regression).
//!
//! For 100 queries the regression budget is two queries. Order changes *inside* the top-3 do not
//! count as a regression; the set must be preserved and the top-1 must stay the same.
//!
//! The synthetic catalog is intentionally lexical-heavy (captions + tags + file names) so the
//! baseline recall is high and the gate is sensitive to pipeline regressions instead of being a
//! loose smoke test. It does **not** replace the real evaluation set: the real G0 baseline is
//! measured by `uv-cli eval run --require-real`.
//!
//! Regenerate the snapshot after an intentional ranking change with:
//!
//! ```text
//! cargo test -p uv-cli --test golden_gate_tests -- --ignored regenerate_golden_snapshot --nocapture
//! ```
//!
//! Review the JSON diff before committing it.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use uv_cli::score_graded_ranking;
use uv_core::{
    AssetFilter, AssetId, AssetKind, CancelToken, RefKind, SearchMode, SearchRequest, SearchToken,
    Space, TagId, TextRole, VectorItem, model_ids,
};
use uv_db::{
    AssetRepo, AssetStatus, CapturedSrc, NewAsset, TagAlbumRepo, VolumeRecord, VolumeRepo,
};
use uv_index::SqliteVecIndex;
use uv_ml::{EmbeddingGemma2Embedder, ModelManagerConfig, OrtModelManager};
use uv_search::{SearchRuntime, tokenize_ptbr};

const QUERY_COUNT: usize = 100;
const CATALOG_ASSET_COUNT: usize = 60;
const MIN_RECALL_AT_10: f64 = 0.90;
const MAX_REGRESSION_RATE: f64 = 0.02;
const GOLDEN_CATALOG: &str = "uv2-08-synthetic-60-v1";
const GOLDEN_SNAPSHOT_JSON: &str = include_str!("fixtures/golden_top10.json");
const NOW: i64 = 1_700_000_000_000;
const VOLUME_ID: &str = "golden-gate-volume";

/// One synthetic theme: three assets and five queries with known relevance.
struct ThemeSpec {
    slug: &'static str,
    /// Full phrase present in the three captions; also the first query.
    phrase: &'static str,
    /// One content word of `phrase`, used to build the two facet queries.
    anchor: &'static str,
    /// Word present only in the hero caption.
    hero_word: &'static str,
    /// Word present only in the alternate caption.
    alt_word: &'static str,
    /// Tag shared by hero + alternate; the second query.
    tag_shared: &'static str,
    /// Tag present only on the third asset; the third query.
    tag_third: &'static str,
}

const THEMES: [ThemeSpec; 20] = [
    ThemeSpec {
        slug: "cachorro_praia",
        phrase: "cachorro na praia",
        anchor: "praia",
        hero_word: "dourado",
        alt_word: "molhado",
        tag_shared: "areia",
        tag_third: "sombreiro",
    },
    ThemeSpec {
        slug: "gato_sofa",
        phrase: "gato no sofa",
        anchor: "sofa",
        hero_word: "dormindo",
        alt_word: "brincando",
        tag_shared: "almofada",
        tag_third: "tapete",
    },
    ThemeSpec {
        slug: "por_do_sol_mar",
        phrase: "por do sol no mar",
        anchor: "mar",
        hero_word: "laranja",
        alt_word: "refletido",
        tag_shared: "horizonte",
        tag_third: "barco",
    },
    ThemeSpec {
        slug: "montanha_neve",
        phrase: "montanha com neve",
        anchor: "montanha",
        hero_word: "alpina",
        alt_word: "congelada",
        tag_shared: "pico",
        tag_third: "cristal",
    },
    ThemeSpec {
        slug: "carro_estrada",
        phrase: "carro vermelho na estrada",
        anchor: "estrada",
        hero_word: "esportivo",
        alt_word: "antigo",
        tag_shared: "asfalto",
        tag_third: "oficina",
    },
    ThemeSpec {
        slug: "bolo_aniversario",
        phrase: "bolo de aniversario",
        anchor: "aniversario",
        hero_word: "chocolate",
        alt_word: "morango",
        tag_shared: "vela",
        tag_third: "convite",
    },
    ThemeSpec {
        slug: "casamento_igreja",
        phrase: "casamento na igreja",
        anchor: "igreja",
        hero_word: "elegante",
        alt_word: "emocionante",
        tag_shared: "alianca",
        tag_third: "buque",
    },
    ThemeSpec {
        slug: "trilha_floresta",
        phrase: "trilha na floresta",
        anchor: "floresta",
        hero_word: "sombria",
        alt_word: "verdejante",
        tag_shared: "musgo",
        tag_third: "cachoeira",
    },
    ThemeSpec {
        slug: "cafe_manha",
        phrase: "cafe da manha",
        anchor: "manha",
        hero_word: "fumegante",
        alt_word: "fresco",
        tag_shared: "xicara",
        tag_third: "padaria",
    },
    ThemeSpec {
        slug: "show_rock",
        phrase: "show de rock",
        anchor: "rock",
        hero_word: "eletrico",
        alt_word: "acustico",
        tag_shared: "palco",
        tag_third: "guitarra",
    },
    ThemeSpec {
        slug: "mergulho_peixes",
        phrase: "mergulho com peixes",
        anchor: "mergulho",
        hero_word: "tropical",
        alt_word: "noturno",
        tag_shared: "corais",
        tag_third: "nadadeira",
    },
    ThemeSpec {
        slug: "bicicleta_parque",
        phrase: "bicicleta no parque",
        anchor: "parque",
        hero_word: "amarela",
        alt_word: "veloz",
        tag_shared: "pedal",
        tag_third: "capacete",
    },
    ThemeSpec {
        slug: "predios_cidade",
        phrase: "predios da cidade a noite",
        anchor: "cidade",
        hero_word: "iluminados",
        alt_word: "encobertos",
        tag_shared: "avenida",
        tag_third: "semaforo",
    },
    ThemeSpec {
        slug: "comida_japonesa",
        phrase: "comida japonesa",
        anchor: "japonesa",
        hero_word: "sushi",
        alt_word: "tempura",
        tag_shared: "hashis",
        tag_third: "missoshiru",
    },
    ThemeSpec {
        slug: "flores_jardim",
        phrase: "flores no jardim",
        anchor: "jardim",
        hero_word: "coloridas",
        alt_word: "perfumadas",
        tag_shared: "rosa",
        tag_third: "regador",
    },
    ThemeSpec {
        slug: "surf_ondas",
        phrase: "surf nas ondas",
        anchor: "ondas",
        hero_word: "radical",
        alt_word: "calmo",
        tag_shared: "prancha",
        tag_third: "neoprene",
    },
    ThemeSpec {
        slug: "museu_historico",
        phrase: "museu historico",
        anchor: "museu",
        hero_word: "antigo",
        alt_word: "moderno",
        tag_shared: "acervo",
        tag_third: "ingresso",
    },
    ThemeSpec {
        slug: "festa_junina",
        phrase: "festa junina",
        anchor: "junina",
        hero_word: "animada",
        alt_word: "tradicional",
        tag_shared: "quadrilha",
        tag_third: "bandeirinha",
    },
    ThemeSpec {
        slug: "corrida_rua",
        phrase: "corrida de rua",
        anchor: "corrida",
        hero_word: "matinal",
        alt_word: "noturna",
        tag_shared: "tenis",
        tag_third: "medalha",
    },
    ThemeSpec {
        slug: "piquenique_campo",
        phrase: "piquenique no campo",
        anchor: "campo",
        hero_word: "ensolarado",
        alt_word: "sombreado",
        tag_shared: "toalha",
        tag_third: "cesta",
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssetRole {
    Hero,
    Alternate,
    Third,
}

impl AssetRole {
    fn suffix(self) -> &'static str {
        match self {
            Self::Hero => "hero",
            Self::Alternate => "alt",
            Self::Third => "third",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Hero => 0,
            Self::Alternate => 1,
            Self::Third => 2,
        }
    }
}

/// One catalog asset before it is written to `library.db`.
struct AssetSpec {
    rel_path: String,
    theme: usize,
    role: AssetRole,
    caption: String,
    note: String,
    tags: Vec<String>,
    kind: AssetKind,
    rating: i32,
    favorite: bool,
}

/// One query and its known graded relevance (`grade` 1..=3).
struct QuerySpec {
    id: String,
    text: String,
    grades: HashMap<String, u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueryKind {
    Phrase,
    SharedTag,
    ThirdTag,
    HeroFacet,
    AlternateFacet,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GoldenSnapshot {
    version: u32,
    catalog: String,
    queries: Vec<GoldenQuery>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GoldenQuery {
    id: String,
    query: String,
    top10: Vec<String>,
}

#[derive(Clone, Debug)]
struct QueryRun {
    id: String,
    query: String,
    top10: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Metrics {
    recall_at_10: f64,
    mrr_at_10: f64,
    ndcg_at_10: f64,
}

#[derive(Clone, Debug)]
struct Regression {
    query_id: String,
    detail: String,
}

struct GateReport {
    query_count: usize,
    metrics: Metrics,
    regressions: Vec<Regression>,
}

impl GateReport {
    /// Applies the two hard thresholds documented in the module header.
    fn verdict(&self) -> Result<(), Vec<String>> {
        let mut problems = Vec::new();
        if !self.metrics.recall_at_10.is_finite() || self.metrics.recall_at_10 < MIN_RECALL_AT_10 {
            problems.push(format!(
                "Recall@10 {:.4} < {:.2}",
                self.metrics.recall_at_10, MIN_RECALL_AT_10
            ));
        }
        let budget = regression_budget(self.query_count);
        if self.regressions.len() > budget {
            problems.push(format!(
                "{} de {} consultas perderam top-1/top-3 (limite: {} = {:.0}%)",
                self.regressions.len(),
                self.query_count,
                budget,
                MAX_REGRESSION_RATE * 100.0
            ));
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems)
        }
    }
}

/// `floor(2% of N)`: the largest number of regressed queries the gate still accepts.
fn regression_budget(query_count: usize) -> usize {
    ((query_count as f64) * MAX_REGRESSION_RATE).floor() as usize
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "uv-cli-golden-gate-{name}-{}-{}",
            std::process::id(),
            uv_db::now_unix_ms()
        ));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Builds the 60-asset catalog (20 themes x 3 roles) purely from the [`THEMES`] table.
fn synthetic_catalog() -> Vec<AssetSpec> {
    let mut assets = Vec::with_capacity(CATALOG_ASSET_COUNT);
    for (theme_index, theme) in THEMES.iter().enumerate() {
        for role in [AssetRole::Hero, AssetRole::Alternate, AssetRole::Third] {
            let (caption, note, tags) = match role {
                AssetRole::Hero => (
                    format!(
                        "{} {} em destaque com {}",
                        theme.phrase, theme.hero_word, theme.tag_shared
                    ),
                    "melhor registro do tema".to_owned(),
                    vec![theme.tag_shared.to_owned()],
                ),
                AssetRole::Alternate => (
                    format!(
                        "{} {} ao fundo com {}",
                        theme.phrase, theme.alt_word, theme.tag_shared
                    ),
                    format!("{} no fim de semana", theme.phrase),
                    vec![theme.tag_shared.to_owned()],
                ),
                AssetRole::Third => (
                    format!("{} visto de longe com {}", theme.phrase, theme.tag_third),
                    format!("{} no arquivo de referencia", theme.phrase),
                    vec![theme.tag_third.to_owned()],
                ),
            };
            // A few videos exercise video/moment results without a second code path.
            let kind = if theme_index % 4 == 0 && role == AssetRole::Third {
                AssetKind::Video
            } else {
                AssetKind::Photo
            };
            let (rating, favorite) = match role {
                AssetRole::Hero => (5, true),
                AssetRole::Alternate => (3, false),
                AssetRole::Third => (1, false),
            };
            assets.push(AssetSpec {
                rel_path: format!(
                    "golden/t{:02}_{}_{}.{}",
                    theme_index + 1,
                    theme.slug,
                    role.suffix(),
                    if kind == AssetKind::Video {
                        "mp4"
                    } else {
                        "jpg"
                    }
                ),
                theme: theme_index,
                role,
                caption,
                note,
                tags,
                kind,
                rating,
                favorite,
            });
        }
    }
    assert_eq!(assets.len(), CATALOG_ASSET_COUNT);
    assets
}

/// Derives the 100 queries and their relevance from the catalog text itself.
fn derive_queries(assets: &[AssetSpec]) -> Vec<QuerySpec> {
    let mut queries = Vec::new();
    for (theme_index, theme) in THEMES.iter().enumerate() {
        let theme_assets: Vec<&AssetSpec> = assets
            .iter()
            .filter(|asset| asset.theme == theme_index)
            .collect();
        assert_eq!(
            theme_assets.len(),
            3,
            "theme {} must have 3 assets",
            theme.slug
        );

        let candidates = [
            (QueryKind::Phrase, theme.phrase.to_owned()),
            (QueryKind::SharedTag, theme.tag_shared.to_owned()),
            (QueryKind::ThirdTag, theme.tag_third.to_owned()),
            (
                QueryKind::HeroFacet,
                format!("{} {}", theme.anchor, theme.hero_word),
            ),
            (
                QueryKind::AlternateFacet,
                format!("{} {}", theme.anchor, theme.alt_word),
            ),
        ];
        for (kind, text) in candidates {
            let query_tokens: HashSet<String> = tokenize_ptbr(&text).into_iter().collect();
            assert!(
                !query_tokens.is_empty(),
                "query {text:?} has no tokens after normalization"
            );

            let mut relevant: Vec<&AssetSpec> = assets
                .iter()
                .filter(|asset| {
                    let field = match kind {
                        QueryKind::Phrase | QueryKind::HeroFacet | QueryKind::AlternateFacet => {
                            &asset.caption
                        }
                        QueryKind::SharedTag | QueryKind::ThirdTag => &asset.tags.join(" "),
                    };
                    let field_tokens: HashSet<String> = tokenize_ptbr(field).into_iter().collect();
                    query_tokens.is_subset(&field_tokens)
                })
                .collect();
            relevant.sort_by_key(|asset| (asset.role.rank(), asset.rel_path.clone()));
            assert!(
                !relevant.is_empty(),
                "theme {} query {text:?} has no relevant assets",
                theme.slug
            );
            assert!(
                relevant.len() <= 10,
                "theme {} query {text:?} has {} relevant assets (max 10)",
                theme.slug,
                relevant.len()
            );
            assert!(
                relevant.iter().all(|asset| asset.theme == theme_index),
                "query {text:?} accidentally matches another theme: {relevant:?}",
                relevant = relevant
                    .iter()
                    .map(|asset| &asset.rel_path)
                    .collect::<Vec<_>>()
            );

            let grades = relevant
                .iter()
                .enumerate()
                .map(|(index, asset)| {
                    let grade = (3u8)
                        .saturating_sub(u8::try_from(index).unwrap_or(u8::MAX))
                        .max(1);
                    (asset.rel_path.clone(), grade)
                })
                .collect();
            queries.push(QuerySpec {
                id: format!("q{:03}", queries.len() + 1),
                text,
                grades,
            });
        }
    }
    assert_eq!(queries.len(), QUERY_COUNT);
    queries
}

fn new_asset(spec: &AssetSpec, index: usize) -> NewAsset {
    let is_video = spec.kind == AssetKind::Video;
    NewAsset {
        volume_id: VOLUME_ID.to_owned(),
        rel_path: spec.rel_path.clone(),
        file_name: spec
            .rel_path
            .rsplit('/')
            .next()
            .unwrap_or(&spec.rel_path)
            .to_owned(),
        ext: Some(if is_video { "mp4" } else { "jpg" }.to_owned()),
        kind: spec.kind,
        mime: Some(if is_video { "video/mp4" } else { "image/jpeg" }.to_owned()),
        size_bytes: 2048,
        mtime_ns: 1000,
        ctime_ns: None,
        content_hash: None,
        quick_hash: None,
        phash: None,
        dominant_color: None,
        aspect_ratio: None,
        burst_group_id: None,
        width: Some(1024),
        height: Some(768),
        duration_ms: is_video.then_some(30_000),
        orientation: None,
        rotation: None,
        has_audio: Some(false),
        captured_at: Some(NOW + i64::try_from(index).unwrap_or(0) * 1000),
        captured_src: Some(CapturedSrc::Exif),
        gps_lat: None,
        gps_lon: None,
        gps_alt: None,
        camera_make: None,
        camera_model: None,
        lens: None,
        iso: None,
        f_number: None,
        exposure: None,
        focal_len: None,
        codec_video: None,
        codec_audio: None,
        fps: None,
        bitrate_bps: None,
        color_primaries: None,
        hdr: None,
        rating: spec.rating,
        favorite: spec.favorite,
        note: Some(spec.note.clone()),
        status: AssetStatus::Ready,
        error: None,
        indexed_at: Some(1000),
        now_ms: NOW,
    }
}

/// Writes assets/tags/captions and their deterministic vectors; returns the DB path and ids in
/// catalog order. No ONNX weights are read: the manager is built from
/// [`ModelManagerConfig::default`] with `DeterministicFallback`.
fn write_library(dir: &Path, specs: &[AssetSpec]) -> (PathBuf, Vec<AssetId>) {
    let db_path = dir.join("library.db");
    let conn: Connection = uv_db::open_rw(&db_path).unwrap();
    VolumeRepo::upsert(
        &conn,
        &VolumeRecord {
            id: VOLUME_ID.to_owned(),
            label: "Golden gate".to_owned(),
            kind: uv_core::VolumeKind::Fixed,
            serial: None,
            mount_path: None,
            fs: None,
            total_bytes: None,
            free_bytes: None,
            last_seen_at: None,
            state: uv_core::VolumeState::Online,
        },
    )
    .unwrap();

    let mut tag_ids: HashMap<String, TagId> = HashMap::new();
    let mut ids = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        let asset_id = AssetRepo::upsert(&conn, &new_asset(spec, index)).unwrap();
        AssetRepo::set_ai_caption(&conn, asset_id, Some(&spec.caption)).unwrap();
        for tag in &spec.tags {
            let tag_id = *tag_ids.entry(tag.clone()).or_insert_with(|| {
                TagAlbumRepo::create_tag(&conn, tag, "auto", None, NOW).unwrap()
            });
            TagAlbumRepo::tag_asset(&conn, asset_id, tag_id, "ai", Some(1.0), NOW).unwrap();
        }
        ids.push(asset_id);
    }
    drop(conn);

    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));
    let embedder = EmbeddingGemma2Embedder::new(Arc::clone(&manager));
    let index = SqliteVecIndex::open(&db_path).unwrap();
    for (asset_id, spec) in ids.iter().zip(specs) {
        let proxy = format!("{} {} {}", spec.caption, spec.note, spec.tags.join(" "));
        let material = embedder
            .embed_text_with_title(&proxy, TextRole::Query, None)
            .unwrap();
        let full = material.full_f32.to_f32_vec().unwrap();
        let mut items = Vec::with_capacity(2);
        for (space, model) in [
            (Space::Visual, model_ids::EMBED_GEMMA2_VISION),
            (Space::Text, model_ids::EMBED_GEMMA2_TEXT),
        ] {
            items.push(VectorItem {
                space,
                model,
                dim: material.search_i8.dim,
                data: material.search_i8.data.clone(),
                ref_kind: RefKind::Photo,
                ref_id: Some(*asset_id),
                asset: *asset_id,
                scene: None,
                frame: None,
                ts_ms: None,
            });
        }
        let refs: Vec<(&VectorItem, Option<&[f32]>)> = items
            .iter()
            .map(|item| (item, Some(full.as_slice())))
            .collect();
        index.upsert_with_full_blobs(&refs).unwrap();
    }
    drop(index);
    (db_path, ids)
}

/// Runs the 100 queries through [`SearchRuntime::from_manager`] (the eval/CLI path).
fn run_queries(
    db_path: &Path,
    queries: &[QuerySpec],
    ids: &[AssetId],
    specs: &[AssetSpec],
) -> Vec<QueryRun> {
    let paths_by_asset: HashMap<AssetId, &str> = ids
        .iter()
        .copied()
        .zip(specs.iter().map(|spec| spec.rel_path.as_str()))
        .collect();
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));
    let runtime = SearchRuntime::from_manager(db_path, manager, SearchMode::Fast, false)
        .expect("deterministic search runtime");
    let cancel = CancelToken::new();
    let mut runs = Vec::with_capacity(queries.len());
    for (index, query) in queries.iter().enumerate() {
        let request = SearchRequest {
            query: query.text.clone(),
            mode: SearchMode::Fast,
            filters: AssetFilter::default(),
            limit: 10,
            group_into_moments: true,
        };
        let output = runtime
            .search(
                &request,
                SearchToken(u64::try_from(index + 1).unwrap_or(u64::MAX)),
                &cancel,
                &mut |_| {},
            )
            .unwrap_or_else(|error| {
                panic!("query {} ({:?}) failed: {error}", query.id, query.text)
            });
        assert_eq!(
            output.plan.plan.filters,
            AssetFilter::default(),
            "query {} ({:?}) must stay free text",
            query.id,
            query.text
        );
        assert!(
            output.plan.plan.semantic_text.is_some(),
            "query {} ({:?}) lost its semantic text",
            query.id,
            query.text
        );
        let mut top10 = Vec::new();
        let mut seen = HashSet::new();
        for moment in output.moments {
            let Some(path) = paths_by_asset.get(&moment.asset) else {
                panic!("search returned an unknown asset id {}", moment.asset);
            };
            if seen.insert((*path).to_owned()) {
                top10.push((*path).to_owned());
            }
        }
        runs.push(QueryRun {
            id: query.id.clone(),
            query: query.text.clone(),
            top10,
        });
    }
    assert!(!runtime.require_real());
    let provenance = runtime.provenance();
    assert!(
        !provenance.is_empty(),
        "the runtime must have committed the search roles"
    );
    assert!(
        provenance
            .iter()
            .all(|info| info.provider == uv_ml::ExecutionProviderKind::DeterministicOffline),
        "the golden gate must never load ONNX: {provenance:?}"
    );
    runs
}

fn compute_metrics(queries: &[QuerySpec], runs: &[QueryRun]) -> Metrics {
    assert_eq!(queries.len(), runs.len());
    let mut sum_recall = 0.0;
    let mut sum_mrr = 0.0;
    let mut sum_ndcg = 0.0;
    for (query, run) in queries.iter().zip(runs) {
        assert_eq!(query.id, run.id);
        let metrics = score_graded_ranking(&run.top10, &query.grades);
        sum_recall += metrics.recall_at_10;
        sum_mrr += metrics.mrr_at_10;
        sum_ndcg += metrics.ndcg_at_10;
    }
    let count = queries.len().max(1) as f64;
    Metrics {
        recall_at_10: sum_recall / count,
        mrr_at_10: sum_mrr / count,
        ndcg_at_10: sum_ndcg / count,
    }
}

/// A query regresses when its top-1 changes or a golden top-3 asset is missing from the current
/// top-3. Reordering inside the top-3 is not a regression.
fn regression_failures(snapshot: &GoldenSnapshot, runs: &[QueryRun]) -> Vec<Regression> {
    let runs_by_id: HashMap<&str, &QueryRun> =
        runs.iter().map(|run| (run.id.as_str(), run)).collect();
    let golden_ids: HashSet<&str> = snapshot
        .queries
        .iter()
        .map(|query| query.id.as_str())
        .collect();
    let mut failures = Vec::new();

    for golden in &snapshot.queries {
        let Some(run) = runs_by_id.get(golden.id.as_str()) else {
            failures.push(Regression {
                query_id: golden.id.clone(),
                detail: "consulta dourada não foi executada".to_owned(),
            });
            continue;
        };

        let golden_top1 = golden.top10.first();
        let current_top1 = run.top10.first();
        if golden_top1 != current_top1 {
            failures.push(Regression {
                query_id: golden.id.clone(),
                detail: format!(
                    "top-1 mudou: dourado {:?}, atual {:?}",
                    golden_top1, current_top1
                ),
            });
            continue;
        }

        let golden_top3: HashSet<&str> = golden.top10.iter().take(3).map(String::as_str).collect();
        let current_top3: HashSet<&str> = run.top10.iter().take(3).map(String::as_str).collect();
        let mut missing: Vec<&str> = golden_top3.difference(&current_top3).copied().collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            failures.push(Regression {
                query_id: golden.id.clone(),
                detail: format!("top-3 perdeu {missing:?}"),
            });
        }
    }

    for run in runs {
        if !golden_ids.contains(run.id.as_str()) {
            failures.push(Regression {
                query_id: run.id.clone(),
                detail: "consulta executada não está no snapshot dourado".to_owned(),
            });
        }
    }

    failures
}

fn load_golden_snapshot() -> GoldenSnapshot {
    serde_json::from_str(GOLDEN_SNAPSHOT_JSON).expect("golden_top10.json must be valid JSON")
}

fn golden_snapshot_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_top10.json")
}

#[test]
fn golden_gate_passes_on_the_current_search_pipeline() {
    let tmp = TempDirGuard::new("main");
    let specs = synthetic_catalog();
    let queries = derive_queries(&specs);
    let snapshot = load_golden_snapshot();

    assert_eq!(snapshot.version, 1);
    assert_eq!(snapshot.catalog, GOLDEN_CATALOG);
    assert_eq!(
        snapshot.queries.len(),
        QUERY_COUNT,
        "the golden snapshot must cover every query"
    );
    let golden_texts: HashMap<&str, &str> = snapshot
        .queries
        .iter()
        .map(|query| (query.id.as_str(), query.query.as_str()))
        .collect();
    for query in &queries {
        assert_eq!(
            golden_texts.get(query.id.as_str()).copied(),
            Some(query.text.as_str()),
            "query {} is out of sync with the golden snapshot",
            query.id
        );
    }

    let started = Instant::now();
    let (db_path, ids) = write_library(tmp.path(), &specs);
    let runs = run_queries(&db_path, &queries, &ids, &specs);
    let elapsed = started.elapsed();

    assert_eq!(runs.len(), QUERY_COUNT);
    for run in &runs {
        assert_eq!(
            run.top10.len(),
            10,
            "query {} must return a full top-10, got {:?}",
            run.id,
            run.top10
        );
        assert_eq!(
            run.top10.iter().collect::<HashSet<_>>().len(),
            run.top10.len(),
            "query {} returned duplicate assets",
            run.id
        );
    }

    let catalog_paths: HashSet<&str> = specs.iter().map(|spec| spec.rel_path.as_str()).collect();
    for golden in &snapshot.queries {
        for path in &golden.top10 {
            assert!(
                catalog_paths.contains(path.as_str()),
                "golden query {} references unknown asset {path}",
                golden.id
            );
        }
    }

    let metrics = compute_metrics(&queries, &runs);
    let regressions = regression_failures(&snapshot, &runs);
    let runs_by_id: HashMap<&str, &QueryRun> =
        runs.iter().map(|run| (run.id.as_str(), run)).collect();
    let exact_top10 = snapshot
        .queries
        .iter()
        .filter(|golden| {
            runs_by_id
                .get(golden.id.as_str())
                .is_some_and(|run| golden.top10 == run.top10)
        })
        .count();
    let mean_top10_overlap = snapshot
        .queries
        .iter()
        .map(|golden| {
            let Some(run) = runs_by_id.get(golden.id.as_str()) else {
                return 0.0;
            };
            let golden_set: HashSet<&str> = golden.top10.iter().map(String::as_str).collect();
            let run_set: HashSet<&str> = run.top10.iter().map(String::as_str).collect();
            let hits = golden_set.intersection(&run_set).count();
            hits as f64 / golden_set.len().max(1) as f64
        })
        .sum::<f64>()
        / snapshot.queries.len().max(1) as f64;

    for (query, run) in queries.iter().zip(&runs) {
        let metrics = score_graded_ranking(&run.top10, &query.grades);
        if metrics.recall_at_10 < 1.0 || metrics.mrr_at_10 < 1.0 {
            println!(
                "partial query {} {:?}: recall@10={:.3} mrr@10={:.3} ndcg@10={:.3} \
                 relevant={} top10={:?}",
                query.id,
                query.text,
                metrics.recall_at_10,
                metrics.mrr_at_10,
                metrics.ndcg_at_10,
                query.grades.len(),
                run.top10
            );
        }
    }

    println!(
        "UV2-08 golden gate: queries={} recall@10={:.4} mrr@10={:.4} ndcg@10={:.4} \
         exact_top10={} mean_top10_overlap={:.4} regressions={} elapsed={:.2}s",
        queries.len(),
        metrics.recall_at_10,
        metrics.mrr_at_10,
        metrics.ndcg_at_10,
        exact_top10,
        mean_top10_overlap,
        regressions.len(),
        elapsed.as_secs_f64()
    );
    for regression in &regressions {
        println!("regression {}: {}", regression.query_id, regression.detail);
    }

    let report = GateReport {
        query_count: queries.len(),
        metrics,
        regressions,
    };
    report.verdict().unwrap_or_else(|problems| {
        panic!("UV2-08 golden gate failed:\n- {}", problems.join("\n- "))
    });
    assert!(
        elapsed.as_secs_f64() < 60.0,
        "the golden gate must stay under 60s in CI, took {:.2}s",
        elapsed.as_secs_f64()
    );
}

/// The committed snapshot must stay a complete, valid top-10 for the synthetic catalog.
#[test]
fn golden_snapshot_has_100_queries_and_a_valid_top10() {
    let snapshot = load_golden_snapshot();
    assert_eq!(snapshot.version, 1);
    assert_eq!(snapshot.catalog, GOLDEN_CATALOG);
    assert_eq!(snapshot.queries.len(), QUERY_COUNT);

    let catalog_paths: HashSet<String> = synthetic_catalog()
        .into_iter()
        .map(|spec| spec.rel_path)
        .collect();
    let mut ids = HashSet::new();
    for query in &snapshot.queries {
        assert!(ids.insert(query.id.clone()), "duplicate id {}", query.id);
        assert!(
            !query.query.trim().is_empty(),
            "query {} is empty",
            query.id
        );
        assert_eq!(
            query.top10.len(),
            10,
            "query {} must have a full top-10",
            query.id
        );
        let unique: HashSet<&str> = query.top10.iter().map(String::as_str).collect();
        assert_eq!(
            unique.len(),
            query.top10.len(),
            "query {} has duplicate assets",
            query.id
        );
        for path in &query.top10 {
            assert!(
                catalog_paths.contains(path),
                "query {} references unknown asset {path}",
                query.id
            );
        }
    }
}

#[test]
fn recall_below_90_percent_fails_the_gate() {
    let report = GateReport {
        query_count: QUERY_COUNT,
        metrics: Metrics {
            recall_at_10: 0.89,
            mrr_at_10: 0.95,
            ndcg_at_10: 0.95,
        },
        regressions: Vec::new(),
    };
    let problems = report.verdict().expect_err("0.89 must fail the 0.90 floor");
    assert!(
        problems.iter().any(|problem| problem.contains("Recall@10")),
        "{problems:?}"
    );

    let report = GateReport {
        query_count: QUERY_COUNT,
        metrics: Metrics {
            recall_at_10: 0.90,
            mrr_at_10: 0.95,
            ndcg_at_10: 0.95,
        },
        regressions: Vec::new(),
    };
    assert!(
        report.verdict().is_ok(),
        "0.90 is the inclusive quality floor"
    );
}

#[test]
fn more_than_two_percent_of_regressions_fails_the_gate() {
    let legal = GateReport {
        query_count: QUERY_COUNT,
        metrics: Metrics {
            recall_at_10: 1.0,
            mrr_at_10: 1.0,
            ndcg_at_10: 1.0,
        },
        regressions: (1..=2)
            .map(|index| Regression {
                query_id: format!("q{index:03}"),
                detail: "top-1 mudou".to_owned(),
            })
            .collect(),
    };
    assert!(
        legal.verdict().is_ok(),
        "2 of 100 queries is exactly the 2% budget"
    );

    let illegal = GateReport {
        query_count: QUERY_COUNT,
        metrics: Metrics {
            recall_at_10: 1.0,
            mrr_at_10: 1.0,
            ndcg_at_10: 1.0,
        },
        regressions: (1..=3)
            .map(|index| Regression {
                query_id: format!("q{index:03}"),
                detail: "top-1 mudou".to_owned(),
            })
            .collect(),
    };
    let problems = illegal
        .verdict()
        .expect_err("3 of 100 queries must exceed the 2% budget");
    assert!(
        problems
            .iter()
            .any(|problem| problem.contains("perderam top-1/top-3")),
        "{problems:?}"
    );

    // The budget is a percentage, not a hard-coded 2: for 50 queries only one regression fits.
    let fifty_two = GateReport {
        query_count: 50,
        metrics: Metrics {
            recall_at_10: 1.0,
            mrr_at_10: 1.0,
            ndcg_at_10: 1.0,
        },
        regressions: (1..=2)
            .map(|index| Regression {
                query_id: format!("q{index:03}"),
                detail: "top-1 mudou".to_owned(),
            })
            .collect(),
    };
    assert!(fifty_two.verdict().is_err());
    assert_eq!(regression_budget(50), 1);
    assert_eq!(regression_budget(100), 2);
    assert_eq!(regression_budget(3), 0);
}

fn snapshot_with(entries: &[(&str, &[&str])]) -> GoldenSnapshot {
    GoldenSnapshot {
        version: 1,
        catalog: "unit-test".to_owned(),
        queries: entries
            .iter()
            .map(|(id, top10)| GoldenQuery {
                id: (*id).to_owned(),
                query: format!("consulta {id}"),
                top10: top10.iter().map(|path| (*path).to_owned()).collect(),
            })
            .collect(),
    }
}

fn run_with(id: &str, top10: &[&str]) -> QueryRun {
    QueryRun {
        id: id.to_owned(),
        query: format!("consulta {id}"),
        top10: top10.iter().map(|path| (*path).to_owned()).collect(),
    }
}

#[test]
fn regression_check_detects_top1_and_top3_losses() {
    let snapshot = snapshot_with(&[
        ("q1", &["a", "b", "c", "d"]),
        ("q2", &["a", "b", "c", "d"]),
        ("q3", &["a", "b", "c", "d"]),
        ("q4", &["a", "b", "c", "d"]),
    ]);
    let runs = vec![
        // top-1 changed even though the top-3 set is the same.
        run_with("q1", &["b", "a", "c", "d"]),
        // a golden top-3 asset disappeared.
        run_with("q2", &["a", "d", "e", "f"]),
        // reordering inside the top-3 is accepted.
        run_with("q3", &["a", "c", "b", "d"]),
        // adding an unrelated result after the top-3 is accepted.
        run_with("q4", &["a", "b", "c", "x", "y"]),
    ];
    let failures = regression_failures(&snapshot, &runs);
    assert_eq!(failures.len(), 2, "{failures:?}");
    assert_eq!(failures[0].query_id, "q1");
    assert!(failures[0].detail.contains("top-1"), "{failures:?}");
    assert_eq!(failures[1].query_id, "q2");
    assert!(failures[1].detail.contains("top-3"), "{failures:?}");
}

#[test]
fn regression_check_reports_missing_and_extra_queries() {
    let snapshot = snapshot_with(&[("q1", &["a", "b", "c"]), ("q2", &["a", "b", "c"])]);
    let runs = vec![run_with("q1", &["a", "b", "c"]), run_with("q9", &["a"])];
    let failures = regression_failures(&snapshot, &runs);
    assert_eq!(failures.len(), 2, "{failures:?}");
    assert!(
        failures
            .iter()
            .any(|failure| failure.query_id == "q2"
                && failure.detail.contains("não foi executada")),
        "{failures:?}"
    );
    assert!(
        failures
            .iter()
            .any(|failure| failure.query_id == "q9"
                && failure.detail.contains("não está no snapshot")),
        "{failures:?}"
    );
}

/// Writes the committed snapshot from the current pipeline. Run only after an intentional
/// ranking change and review the diff.
#[test]
#[ignore = "regenerates tests/fixtures/golden_top10.json"]
fn regenerate_golden_snapshot() {
    let tmp = TempDirGuard::new("regenerate");
    let specs = synthetic_catalog();
    let queries = derive_queries(&specs);
    let (db_path, ids) = write_library(tmp.path(), &specs);
    let runs = run_queries(&db_path, &queries, &ids, &specs);
    let snapshot = GoldenSnapshot {
        version: 1,
        catalog: GOLDEN_CATALOG.to_owned(),
        queries: runs
            .into_iter()
            .map(|run| GoldenQuery {
                id: run.id,
                query: run.query,
                top10: run.top10,
            })
            .collect(),
    };
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"version\": {},\n", snapshot.version));
    json.push_str(&format!(
        "  \"catalog\": {},\n",
        serde_json::to_string(&snapshot.catalog).unwrap()
    ));
    json.push_str("  \"queries\": [\n");
    for (index, query) in snapshot.queries.iter().enumerate() {
        json.push_str("    ");
        json.push_str(&serde_json::to_string(query).unwrap());
        if index + 1 < snapshot.queries.len() {
            json.push(',');
        }
        json.push('\n');
    }
    json.push_str("  ]\n}\n");
    fs::write(golden_snapshot_path(), json).unwrap();
    println!(
        "wrote {} queries to {}",
        snapshot.queries.len(),
        golden_snapshot_path().display()
    );
}
