use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use image::{ImageBuffer, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use uv_core::{CancelToken, UvError};
use uv_ingest::scan_directory;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabeledQuery {
    pub id: String,
    pub query: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default)]
    pub relevant_rel_paths: Vec<String>,
    #[serde(default)]
    pub expected_ts_ms: Option<i64>,
}

fn default_mode() -> String {
    "fast".to_owned()
}

/// 100 distinct PT-BR visual/semantic themes (`10` photos per theme = `1,000` photos).
pub const PTBR_THEMES: &[(&str, &str)] = &[
    ("cachorro na praia", "cachorro-na-praia"),
    ("montanha coberta de neve", "montanha-coberta-de-neve"),
    ("gato dormindo no sofa", "gato-dormindo-no-sofa"),
    ("carro esportivo vermelho", "carro-esportivo-vermelho"),
    ("por do sol no oceano", "por-do-sol-no-oceano"),
    ("cachoeira na floresta", "cachoeira-na-floresta"),
    ("jantar de macarrao", "jantar-de-macarrao"),
    ("show de rock palco", "show-de-rock-palco"),
    ("ponte iluminada noite", "ponte-iluminada-noite"),
    ("cafe da manha pao", "cafe-da-manha-pao"),
    ("bicicleta no parque", "bicicleta-no-parque"),
    ("estante de livros antigos", "estante-de-livros-antigos"),
    ("crianca jogando futebol", "crianca-jogando-futebol"),
    ("navio no porto azul", "navio-no-porto-azul"),
    ("aviao acima das nuvens", "aviao-acima-das-nuvens"),
    ("jardim de girassois", "jardim-de-girassois"),
    ("fogueira no acampamento", "fogueira-no-acampamento"),
    ("chuva na janela vidro", "chuva-na-janela-vidro"),
    ("trem passando na serra", "trem-passando-na-serra"),
    ("bolo de chocolate festa", "bolo-de-chocolate-festa"),
    ("violao acustico madeira", "violao-acustico-madeira"),
    ("farol na costa rochosa", "farol-na-costa-rochosa"),
    ("mercado de frutas frescas", "mercado-de-frutas-frescas"),
    ("escadaria historica pedra", "escadaria-historica-pedra"),
    ("surfista pegando onda", "surfista-pegando-onda"),
    ("neblina na estrada rural", "neblina-na-estrada-rural"),
    ("passaro colorido galho", "passaro-colorido-galho"),
    ("notebook mesa escritorio", "notebook-mesa-escritorio"),
    ("arco iris apos tempestade", "arco-iris-apos-tempestade"),
    ("igreja antiga praca", "igreja-antiga-praca"),
    ("trilha na mata atlantica", "trilha-na-mata-atlantica"),
    ("lago espelhado amanhecer", "lago-espelhado-amanhecer"),
    ("sorvete casquinha verao", "sorvete-casquinha-verao"),
    ("teatro palco cortinas", "teatro-palco-cortinas"),
    ("motocicleta estrada asfalto", "motocicleta-estrada-asfalto"),
    ("balao colorido ceu", "balao-colorido-ceu"),
    ("recife de corais mergulho", "recife-de-corais-mergulho"),
    ("cavalo correndo pasto", "cavalo-correndo-pasto"),
    ("quadro pintura aquarela", "quadro-pintura-aquarela"),
    ("pizza forno a lenha", "pizza-forno-a-lenha"),
    (
        "estacao de metro movimentada",
        "estacao-de-metro-movimentada",
    ),
    ("ceu estrelado deserto", "ceu-estrelado-deserto"),
    ("borboleta pousada na flor", "borboleta-pousada-na-flor"),
    ("barco a vela mar", "barco-a-vela-mar"),
    ("castelo medieval colina", "castelo-medieval-colina"),
    ("rio serpenteando vale", "rio-serpenteando-vale"),
    ("arranha ceu vidro reflexo", "arranha-ceu-vidro-reflexo"),
    ("vinhedo colheita uvas", "vinhedo-colheita-uvas"),
    ("churrasco domingo quintal", "churrasco-domingo-quintal"),
    ("piano de cauda concerto", "piano-de-cauda-concerto"),
    ("tartaruga marinha nadando", "tartaruga-marinha-nadando"),
    ("dunas de areia dourada", "dunas-de-areia-dourada"),
    ("fogos de artificio ano novo", "fogos-de-artificio-ano-novo"),
    ("quadra de basquete urbana", "quadra-de-basquete-urbana"),
    ("xicara de cha quente", "xicara-de-cha-quente"),
    ("piscina borda infinita", "piscina-borda-infinita"),
    ("biblioteca teto abobadado", "biblioteca-teto-abobadado"),
    ("teleferico sobre cidade", "teleferico-sobre-cidade"),
    ("cacto florido sertao", "cacto-florido-sertao"),
    ("peixe palhaco anemona", "peixe-palhaco-anemona"),
    ("atelier de ceramica barro", "atelier-de-ceramica-barro"),
    ("campo de lavanda roxo", "campo-de-lavanda-roxo"),
    ("maratona corrida avenida", "maratona-corrida-avenida"),
    ("panda comendo bambu", "panda-comendo-bambu"),
    (
        "observatorio astronomico cupula",
        "observatorio-astronomico-cupula",
    ),
    ("pescador cais madeira", "pescador-cais-madeira"),
    ("mochila trilha montanhismo", "mochila-trilha-montanhismo"),
    ("tulipas vermelhas primavera", "tulipas-vermelhas-primavera"),
    ("camera fotografica vintage", "camera-fotografica-vintage"),
    ("padaria paes artesanais", "padaria-paes-artesanais"),
    ("neve caindo pinheiros", "neve-caindo-pinheiros"),
    ("onibus escolar amarelo", "onibus-escolar-amarelo"),
    ("parque de diversoes roda", "parque-de-diversoes-roda"),
    ("lanchonete neon retro", "lanchonete-neon-retro"),
    ("golfinho saltando agua", "golfinho-saltando-agua"),
    ("flamengo lagoa rasa", "flamengo-lagoa-rasa"),
    ("feira de artesanato local", "feira-de-artesanato-local"),
    ("religioes vitral colorido", "religioes-vitral-colorido"),
    ("relogio de bolso antigo", "relogio-de-bolso-antigo"),
    ("estadio lotado torcida", "estadio-lotado-torcida"),
    ("geleira azul patagonia", "geleira-azul-patagonia"),
    ("palmeiras vento litoral", "palmeiras-vento-litoral"),
    ("tucano bico laranja", "tucano-bico-laranja"),
    ("salada colorida tigela", "salada-colorida-tigela"),
    (
        "oficina mecanica ferramentas",
        "oficina-mecanica-ferramentas",
    ),
    ("museu escultura marmore", "museu-escultura-marmore"),
    ("coruja galho noturno", "coruja-galho-noturno"),
    ("caiaque aguas cristalinas", "caiaque-aguas-cristalinas"),
    ("lanternas papel festival", "lanternas-papel-festival"),
    ("harpa dourada orquestra", "harpa-dourada-orquestra"),
    ("vulcao fumaca horizonte", "vulcao-fumaca-horizonte"),
    ("quiosque coco praia", "quiosque-coco-praia"),
    ("horta organica tomate", "horta-organica-tomate"),
    ("skates pista concreto", "skates-pista-concreto"),
    ("baleia cauda oceano", "baleia-cauda-oceano"),
    ("mosaico azulejo portugues", "mosaico-azulejo-portugues"),
    ("trator lavoura verde", "trator-lavoura-verde"),
    ("sushi barca madeira", "sushi-barca-madeira"),
    ("caverna estalactites luz", "caverna-estalactites-luz"),
    ("astronauta capacete reflexo", "astronauta-capacete-reflexo"),
];

pub fn expected_rel_path(theme_idx: usize, variant_idx: usize) -> String {
    let (_, slug) = PTBR_THEMES[theme_idx % PTBR_THEMES.len()];
    format!("theme-{theme_idx:03}/{theme_idx:03}-{slug}-{variant_idx:02}.jpg")
}

/// Ensures `root` contains at least `count` varied synthetic JPEG images (10 variants across 100 themes).
pub fn ensure_photos_fixture(root: &Path, count: usize) -> Result<usize, UvError> {
    fs::create_dir_all(root)?;
    let cancel = CancelToken::new();
    let existing = scan_directory(root, &cancel)?;
    if existing.len() >= count {
        return Ok(existing.len());
    }

    let themes_len = PTBR_THEMES.len();
    let variants_per_theme = count.div_ceil(themes_len).max(1);
    let mut created = 0usize;

    'outer: for theme_idx in 0..themes_len {
        for var_idx in 0..variants_per_theme {
            if created >= count {
                break 'outer;
            }
            let rel = expected_rel_path(theme_idx, var_idx);
            let abs = root.join(&rel);
            if !abs.exists() {
                if let Some(parent) = abs.parent() {
                    fs::create_dir_all(parent)?;
                }
                let img = synthesize_theme_image(theme_idx, var_idx, 192, 144);
                img.save_with_format(&abs, image::ImageFormat::Jpeg)
                    .map_err(|e| UvError::Media(format!("failed to write fixture JPEG: {e}")))?;
            }
            created += 1;
        }
    }

    let after = scan_directory(root, &cancel)?;
    Ok(after.len())
}

fn synthesize_theme_image(theme_idx: usize, var_idx: usize, w: u32, h: u32) -> RgbImage {
    let seed =
        ((theme_idx as u32).wrapping_mul(2654435761)) ^ ((var_idx as u32).wrapping_mul(1597334677));
    let base_r = ((seed >> 16) & 0xff) as u8;
    let base_g = ((seed >> 8) & 0xff) as u8;
    let base_b = (seed & 0xff) as u8;

    let mut img: RgbImage = ImageBuffer::new(w, h);
    let cx = ((theme_idx * 17 + var_idx * 29) as u32) % w.max(1);
    let cy = ((theme_idx * 31 + var_idx * 13) as u32) % h.max(1);

    for (x, y, px) in img.enumerate_pixels_mut() {
        let dx = x.abs_diff(cx);
        let dy = y.abs_diff(cy);
        let dist2 = dx * dx + dy * dy;
        let ring = ((dist2 / 48) as u8).wrapping_mul(17);
        let grad_x = ((x * 255) / w.max(1)) as u8;
        let grad_y = ((y * 255) / h.max(1)) as u8;
        let r = base_r.wrapping_add(grad_x / 2).wrapping_add(ring / 3);
        let g = base_g.wrapping_add(grad_y / 2).wrapping_sub(ring / 4);
        let b = base_b
            .wrapping_add(((x ^ y) as u8) / 3)
            .wrapping_add((var_idx * 23) as u8);
        *px = Rgb([r, g, b]);
    }
    img
}

/// Ensures `queries_path` (`fixtures/queries.jsonl`) and `golden_path` (`fixtures/golden.jsonl`) exist
/// with 100 labeled PT-BR queries covering `PTBR_THEMES`.
pub fn ensure_queries_and_golden(
    queries_path: &Path,
    golden_path: &Path,
) -> Result<Vec<LabeledQuery>, UvError> {
    if queries_path.is_file() && golden_path.is_file() {
        return load_labeled_queries(golden_path);
    }

    let queries = default_100_labeled_queries();
    if !queries_path.is_file() {
        write_jsonl(queries_path, &queries)?;
    }
    if !golden_path.is_file() {
        write_jsonl(golden_path, &queries)?;
    }
    Ok(queries)
}

pub fn default_100_labeled_queries() -> Vec<LabeledQuery> {
    PTBR_THEMES
        .iter()
        .enumerate()
        .map(|(theme_idx, (query_text, _))| {
            let relevant_rel_paths = (0..10)
                .map(|var_idx| expected_rel_path(theme_idx, var_idx))
                .collect();
            LabeledQuery {
                id: format!("q{:03}", theme_idx + 1),
                query: (*query_text).to_owned(),
                mode: "fast".to_owned(),
                relevant_rel_paths,
                expected_ts_ms: None,
            }
        })
        .collect()
}

pub fn load_labeled_queries(path: &Path) -> Result<Vec<LabeledQuery>, UvError> {
    if !path.is_file() {
        // Auto-generate standard 100-query fixture when missing on first run.
        let generated = default_100_labeled_queries();
        write_jsonl(path, &generated)?;
        return Ok(generated);
    }
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: LabeledQuery = serde_json::from_str(trimmed).map_err(|e| {
            UvError::InvalidInput(format!(
                "invalid JSONL line {} in {}: {e}",
                idx + 1,
                path.display()
            ))
        })?;
        out.push(item);
    }
    Ok(out)
}

fn write_jsonl(path: &Path, items: &[LabeledQuery]) -> Result<(), UvError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for item in items {
        serde_json::to_writer(&mut writer, item)
            .map_err(|e| UvError::InvalidInput(format!("JSONL serialize error: {e}")))?;
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}

/// Resolves `--library <path>` into `(db_path, cache_dir)`.
pub fn resolve_library_paths(library: &Path) -> (PathBuf, PathBuf) {
    let is_db_file = library
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("db") || ext.eq_ignore_ascii_case("sqlite"));
    if is_db_file {
        let parent = library
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let cache = parent.join("cache");
        (library.to_path_buf(), cache)
    } else {
        (library.join("library.db"), library.join("cache"))
    }
}
