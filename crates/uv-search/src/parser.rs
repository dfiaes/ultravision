use std::collections::HashMap;

use uv_core::{
    AspectRatioFilter, AspectRatioKind, AssetFilter, AssetKind, DateRange, ModelId, PersonId,
    PlaceId, PlannerContext, QueryPlan, QueryPlanner, SearchMode, TagId, UvError,
};

use crate::normalizer::{normalize_ptbr, tokenize_ptbr};

const MILLIS_PER_DAY: i64 = 86_400_000;

/// Rich parse output containing both the [`QueryPlan`] and resolved entity names.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetailedQueryPlan {
    pub plan: QueryPlan,
    pub matched_people_names: Vec<String>,
    pub matched_place_names: Vec<String>,
    pub matched_tag_names: Vec<String>,
}

/// Deterministic PT-BR query parser implementing [`uv_core::QueryPlanner`].
///
/// Extracts structured filters (relative/explicit dates, media kinds, favorite, rating,
/// speech/text flags, people, places, and tags) while leaving clean semantic/lexical terms.
#[derive(Clone, Debug, Default)]
pub struct DeterministicQueryPlanner {
    people_ids: HashMap<String, PersonId>,
    place_ids: HashMap<String, PlaceId>,
    tag_ids: HashMap<String, TagId>,
}

impl DeterministicQueryPlanner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_catalog_maps(
        people_ids: HashMap<String, PersonId>,
        place_ids: HashMap<String, PlaceId>,
        tag_ids: HashMap<String, TagId>,
    ) -> Self {
        Self {
            people_ids: people_ids
                .into_iter()
                .map(|(k, v)| (normalize_ptbr(&k), v))
                .collect(),
            place_ids: place_ids
                .into_iter()
                .map(|(k, v)| (normalize_ptbr(&k), v))
                .collect(),
            tag_ids: tag_ids
                .into_iter()
                .map(|(k, v)| (normalize_ptbr(&k), v))
                .collect(),
        }
    }

    pub fn parse_detailed(&self, raw: &str, ctx: &PlannerContext) -> DetailedQueryPlan {
        let norm = normalize_ptbr(raw);
        let mut remaining = format!(" {norm} ");
        let mut filters = AssetFilter::default();
        let mut mode = SearchMode::Fast;
        let mut matched_people_names = Vec::new();
        let mut matched_place_names = Vec::new();
        let mut matched_tag_names = Vec::new();

        // 1. Deep mode hints (the bare word "deep" is ordinary free text).
        if contains_phrase(&remaining, "busca profunda")
            || contains_phrase(&remaining, "modo:deep")
            || contains_phrase(&remaining, "mode:deep")
            || contains_phrase(&remaining, "deep:sim")
        {
            mode = SearchMode::Deep;
            remaining = remove_phrase(&remaining, "busca profunda");
            remaining = remove_phrase(&remaining, "modo:deep");
            remaining = remove_phrase(&remaining, "mode:deep");
            remaining = remove_phrase(&remaining, "deep:sim");
        }

        // 2. Media kinds (prefixed and keywords)
        let mut kinds = Vec::new();
        for (kw, kind) in [
            ("tipo:fotos", AssetKind::Photo),
            ("tipo:foto", AssetKind::Photo),
            ("tipo:imagens", AssetKind::Photo),
            ("tipo:imagem", AssetKind::Photo),
            ("kind:photos", AssetKind::Photo),
            ("kind:photo", AssetKind::Photo),
            ("kind:images", AssetKind::Photo),
            ("kind:image", AssetKind::Photo),
            ("tipo:videos", AssetKind::Video),
            ("tipo:video", AssetKind::Video),
            ("tipo:filmes", AssetKind::Video),
            ("tipo:filme", AssetKind::Video),
            ("kind:videos", AssetKind::Video),
            ("kind:video", AssetKind::Video),
            ("tipo:audios", AssetKind::Audio),
            ("tipo:audio", AssetKind::Audio),
            ("tipo:gravacoes", AssetKind::Audio),
            ("tipo:gravacao", AssetKind::Audio),
            ("kind:audios", AssetKind::Audio),
            ("kind:audio", AssetKind::Audio),
            ("fotos", AssetKind::Photo),
            ("foto", AssetKind::Photo),
            ("imagens", AssetKind::Photo),
            ("imagem", AssetKind::Photo),
            ("videos", AssetKind::Video),
            ("video", AssetKind::Video),
            ("filmes", AssetKind::Video),
            ("filme", AssetKind::Video),
            ("audios", AssetKind::Audio),
            ("audio", AssetKind::Audio),
            ("gravacoes", AssetKind::Audio),
            ("gravacao", AssetKind::Audio),
        ] {
            if contains_phrase(&remaining, kw) {
                if !kinds.contains(&kind) {
                    kinds.push(kind);
                }
                remaining = remove_phrase(&remaining, kw);
            }
        }
        if !kinds.is_empty() {
            filters.kinds = Some(kinds);
        }

        // 3. Favorite & rating & speech/text hints
        for fav_kw in ["favoritos", "favoritas", "favorito", "favorita"] {
            if contains_phrase(&remaining, fav_kw) {
                filters.favorite_only = true;
                remaining = remove_phrase(&remaining, fav_kw);
            }
        }

        if contains_phrase(&remaining, "com fala") || contains_phrase(&remaining, "transcricao") {
            filters.has_speech = Some(true);
            remaining = remove_phrase(&remaining, "com fala");
            remaining = remove_phrase(&remaining, "transcricao");
        }
        if contains_phrase(&remaining, "com texto")
            || contains_phrase(&remaining, "texto:ocr")
            || contains_phrase(&remaining, "ocr:sim")
            || contains_phrase(&remaining, "has:ocr")
        {
            filters.has_text = Some(true);
            remaining = remove_phrase(&remaining, "com texto");
            remaining = remove_phrase(&remaining, "texto:ocr");
            remaining = remove_phrase(&remaining, "ocr:sim");
            remaining = remove_phrase(&remaining, "has:ocr");
        }

        if let Some((rating, matched_expr)) = extract_min_rating(&remaining) {
            filters.min_rating = Some(rating);
            remaining = remove_phrase(&remaining, &matched_expr);
        }

        if let Some((color, matched_expr)) = extract_dominant_color(&remaining) {
            filters.dominant_color = Some(color);
            remaining = remove_phrase(&remaining, &matched_expr);
        }

        if let Some((aspect, matched_expr)) = extract_aspect_ratio(&remaining) {
            filters.aspect_ratio = Some(aspect);
            remaining = remove_phrase(&remaining, &matched_expr);
        }

        // 3b. Opt-in adult filter (F3.8). The bare words "adulto"/"adult" stay free text.
        if let Some((adult, matched_expr)) = extract_adult_filter(&remaining) {
            filters.adult = Some(adult);
            remaining = remove_phrase(&remaining, &matched_expr);
        }

        // 4. Dates (relative PT-BR phrases + explicit 4-digit year)
        let (now_year, now_month, _now_day) = civil_from_unix_ms(ctx.now_unix_ms);
        if contains_phrase(&remaining, "hoje") {
            let day_start = start_of_day_ms(ctx.now_unix_ms);
            filters.date = Some(DateRange {
                start_ms: Some(day_start),
                end_ms: Some(day_start + MILLIS_PER_DAY - 1),
            });
            remaining = remove_phrase(&remaining, "hoje");
        } else if contains_phrase(&remaining, "ontem") {
            let day_start = start_of_day_ms(ctx.now_unix_ms) - MILLIS_PER_DAY;
            filters.date = Some(DateRange {
                start_ms: Some(day_start),
                end_ms: Some(day_start + MILLIS_PER_DAY - 1),
            });
            remaining = remove_phrase(&remaining, "ontem");
        } else if contains_phrase(&remaining, "esta semana")
            || contains_phrase(&remaining, "essa semana")
            || contains_phrase(&remaining, "ultimos 7 dias")
        {
            filters.date = Some(DateRange {
                start_ms: Some(ctx.now_unix_ms - 7 * MILLIS_PER_DAY),
                end_ms: Some(ctx.now_unix_ms),
            });
            remaining = remove_phrase(&remaining, "esta semana");
            remaining = remove_phrase(&remaining, "essa semana");
            remaining = remove_phrase(&remaining, "ultimos 7 dias");
        } else if contains_phrase(&remaining, "ano passado") {
            filters.date = Some(year_range_ms(now_year - 1));
            remaining = remove_phrase(&remaining, "ano passado");
        } else if contains_phrase(&remaining, "este ano") || contains_phrase(&remaining, "esse ano")
        {
            filters.date = Some(year_range_ms(now_year));
            remaining = remove_phrase(&remaining, "este ano");
            remaining = remove_phrase(&remaining, "esse ano");
        } else if contains_phrase(&remaining, "mes passado") {
            let (py, pm) = if now_month == 1 {
                (now_year - 1, 12)
            } else {
                (now_year, now_month - 1)
            };
            filters.date = Some(month_range_ms(py, pm));
            remaining = remove_phrase(&remaining, "mes passado");
        } else if contains_phrase(&remaining, "este mes") || contains_phrase(&remaining, "esse mes")
        {
            filters.date = Some(month_range_ms(now_year, now_month));
            remaining = remove_phrase(&remaining, "este mes");
            remaining = remove_phrase(&remaining, "esse mes");
        } else if let Some((year, matched_expr)) = extract_explicit_year(&remaining) {
            filters.date = Some(year_range_ms(year));
            remaining = remove_phrase(&remaining, &matched_expr);
        }

        // 5. Known people (match longer names first)
        let mut all_people: Vec<String> = ctx.known_people.clone();
        for k in self.people_ids.keys() {
            if !all_people.iter().any(|p| normalize_ptbr(p) == *k) {
                all_people.push(k.clone());
            }
        }
        all_people.sort_by_key(|p| std::cmp::Reverse(p.len()));
        for person in all_people {
            let p_norm = normalize_ptbr(&person);
            if p_norm.is_empty() {
                continue;
            }
            let prefix_pessoa = format!("pessoa:{p_norm}");
            let prefix_person = format!("person:{p_norm}");
            let has_explicit = contains_phrase(&remaining, &prefix_pessoa)
                || contains_phrase(&remaining, &prefix_person);
            let has_implicit =
                !is_descriptive_word(&p_norm) && contains_phrase(&remaining, &p_norm);

            if has_explicit || has_implicit {
                matched_people_names.push(person.clone());
                if let Some(&pid) = self.people_ids.get(&p_norm)
                    && !filters.people.contains(&pid)
                {
                    filters.people.push(pid);
                }
                if has_explicit {
                    remaining = remove_phrase(&remaining, &prefix_pessoa);
                    remaining = remove_phrase(&remaining, &prefix_person);
                }
                // An implicit person name is a ranking reinforcement, not a filter-only
                // token: keep it in the free-text query.
            }
        }

        // 6. Known places
        let mut all_places: Vec<String> = ctx.known_places.clone();
        for k in self.place_ids.keys() {
            if !all_places.iter().any(|p| normalize_ptbr(p) == *k) {
                all_places.push(k.clone());
            }
        }
        all_places.sort_by_key(|p| std::cmp::Reverse(p.len()));
        for place in all_places {
            let pl_norm = normalize_ptbr(&place);
            if pl_norm.is_empty() {
                continue;
            }
            let prefix_lugar = format!("lugar:{pl_norm}");
            let prefix_place = format!("place:{pl_norm}");
            let has_explicit = contains_phrase(&remaining, &prefix_lugar)
                || contains_phrase(&remaining, &prefix_place);
            let has_implicit =
                !is_descriptive_word(&pl_norm) && contains_phrase(&remaining, &pl_norm);

            if has_explicit || has_implicit {
                matched_place_names.push(place.clone());
                if let Some(&pl_id) = self.place_ids.get(&pl_norm)
                    && !filters.places.contains(&pl_id)
                {
                    filters.places.push(pl_id);
                }
                if has_explicit {
                    remaining = remove_phrase(&remaining, &prefix_lugar);
                    remaining = remove_phrase(&remaining, &prefix_place);
                } else {
                    for prep in ["em", "na", "no", "de"] {
                        remaining = remove_phrase(&remaining, &format!("{prep} {pl_norm}"));
                    }
                    remaining = remove_phrase(&remaining, &pl_norm);
                }
            }
        }

        // 7. Known tags
        let mut all_tags: Vec<String> = ctx.known_tags.clone();
        for k in self.tag_ids.keys() {
            if !all_tags.iter().any(|t| normalize_ptbr(t) == *k) {
                all_tags.push(k.clone());
            }
        }
        all_tags.sort_by_key(|t| std::cmp::Reverse(t.len()));
        for tag in all_tags {
            let t_norm = normalize_ptbr(&tag);
            if t_norm.is_empty() {
                continue;
            }
            let prefix_tag = format!("tag:{t_norm}");
            let prefix_hash = format!("#{t_norm}");
            let has_explicit = contains_phrase(&remaining, &prefix_tag)
                || contains_phrase(&remaining, &prefix_hash);

            if has_explicit {
                matched_tag_names.push(tag.clone());
                if let Some(&tid) = self.tag_ids.get(&t_norm)
                    && !filters.tags.contains(&tid)
                {
                    filters.tags.push(tid);
                }
                remaining = remove_phrase(&remaining, &prefix_tag);
                remaining = remove_phrase(&remaining, &prefix_hash);
            }
        }

        // Clean trailing prepositions left over from stripped filters ("em", "de", "com")
        let tokens: Vec<String> = tokenize_ptbr(&remaining)
            .into_iter()
            .filter(|t| !matches!(t.as_str(), "em" | "de" | "da" | "do" | "no" | "na" | "com"))
            .collect();

        let has_structured_filters = filters != AssetFilter::default();
        let semantic_text = if tokens.is_empty() {
            if has_structured_filters {
                None
            } else {
                let fallback = tokenize_ptbr(raw);
                if fallback.is_empty() {
                    None
                } else {
                    Some(fallback.join(" "))
                }
            }
        } else {
            Some(tokens.join(" "))
        };

        let lexical_terms = tokens;

        DetailedQueryPlan {
            plan: QueryPlan {
                semantic_text,
                lexical_terms,
                filters,
                mode,
            },
            matched_people_names,
            matched_place_names,
            matched_tag_names,
        }
    }
}

impl QueryPlanner for DeterministicQueryPlanner {
    fn model_id(&self) -> ModelId {
        ModelId::new("planner.deterministic.ptbr@1.0")
    }

    fn plan(&self, raw: &str, ctx: &PlannerContext) -> Result<QueryPlan, UvError> {
        Ok(self.parse_detailed(raw, ctx).plan)
    }
}

fn contains_phrase(haystack_padded: &str, phrase: &str) -> bool {
    let needle = format!(" {phrase} ");
    haystack_padded.contains(&needle)
}

fn remove_phrase(haystack_padded: &str, phrase: &str) -> String {
    let needle = format!(" {phrase} ");
    let mut out = haystack_padded.to_owned();
    while let Some(idx) = out.find(&needle) {
        out.replace_range(idx..idx + needle.len(), " ");
    }
    out
}

fn extract_explicit_year(padded: &str) -> Option<(i32, String)> {
    let tokens: Vec<&str> = padded.split_whitespace().collect();
    for (index, token) in tokens.iter().enumerate() {
        if let Some(rest) = token.strip_prefix("ano:")
            && rest.len() == 4
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(year) = rest.parse::<i32>()
            && (1970..=2099).contains(&year)
        {
            return Some((year, (*token).to_owned()));
        }
        if (*token == "em" || *token == "de")
            && let Some(next) = tokens.get(index + 1)
            && next.len() == 4
            && next.chars().all(|c| c.is_ascii_digit())
            && let Ok(year) = next.parse::<i32>()
            && (1970..=2099).contains(&year)
        {
            return Some((year, format!("{token} {next}")));
        }
    }
    None
}

/// Extracts the opt-in adult filter (F3.8): `adulto:sim`, `adulto:não` (normalized to
/// `adulto:nao`), `adult:yes` and `adult:no`, with/without accents.
///
/// Returns `None` when the query has no such token, which is the default: adult content is
/// never filtered unless the user asks for it. The bare words "adulto"/"adult" are ordinary
/// free text and remain in the semantic query.
fn extract_adult_filter(padded: &str) -> Option<(bool, String)> {
    for token in padded.split_whitespace() {
        let Some(value) = token
            .strip_prefix("adulto:")
            .or_else(|| token.strip_prefix("adult:"))
        else {
            continue;
        };
        match value {
            "sim" | "yes" | "true" | "1" => return Some((true, token.to_owned())),
            "nao" | "no" | "false" | "0" => return Some((false, token.to_owned())),
            _ => {}
        }
    }
    None
}

fn extract_min_rating(padded: &str) -> Option<(i32, String)> {
    let tokens: Vec<&str> = padded.split_whitespace().collect();
    for (i, tok) in tokens.iter().enumerate() {
        if let Some(rest) = tok.strip_prefix("rating:")
            && let Ok(n) = rest.parse::<i32>()
            && (1..=5).contains(&n)
        {
            return Some((n, (*tok).to_owned()));
        }
        if let Some(next) = tokens.get(i + 1)
            && (*next == "estrelas" || *next == "estrela")
        {
            let digits = tok.trim_end_matches('+');
            if let Ok(n) = digits.parse::<i32>()
                && (1..=5).contains(&n)
            {
                return Some((n, format!("{tok} {next}")));
            }
        }
    }
    None
}

fn is_known_color_word(word: &str) -> bool {
    matches!(
        word,
        "preto"
            | "preta"
            | "pretos"
            | "pretas"
            | "black"
            | "branco"
            | "branca"
            | "brancos"
            | "brancas"
            | "white"
            | "cinza"
            | "cinzas"
            | "gray"
            | "grey"
            | "vermelho"
            | "vermelha"
            | "vermelhos"
            | "vermelhas"
            | "red"
            | "verde"
            | "verdes"
            | "green"
            | "azul"
            | "azuis"
            | "blue"
            | "amarelo"
            | "amarela"
            | "amarelos"
            | "amarelas"
            | "yellow"
            | "laranja"
            | "laranjas"
            | "orange"
            | "roxo"
            | "roxa"
            | "roxos"
            | "roxas"
            | "purple"
            | "violeta"
            | "rosa"
            | "rosas"
            | "pink"
            | "ciano"
            | "cyan"
            | "turquesa"
    )
}

/// Identifies descriptive photography, environmental, action, and explicit/adult terms
/// that must remain in free-text search unless explicitly written with a `key:value` or `#` prefix.
pub fn is_descriptive_word(word: &str) -> bool {
    let w = word.trim();
    if is_known_color_word(w) {
        return true;
    }
    matches!(
        w,
        "paisagem"
            | "paisagens"
            | "retrato"
            | "retratos"
            | "landscape"
            | "portrait"
            | "praia"
            | "praias"
            | "mar"
            | "montanha"
            | "montanhas"
            | "floresta"
            | "natureza"
            | "cidade"
            | "urbano"
            | "rural"
            | "ceu"
            | "por do sol"
            | "nascer do sol"
            | "noite"
            | "dia"
            | "festa"
            | "aniversario"
            | "casamento"
            | "viagem"
            | "bonito"
            | "bonita"
            | "bonitos"
            | "bonitas"
            | "lindo"
            | "linda"
            | "lindos"
            | "lindas"
            | "antigo"
            | "antiga"
            | "antigos"
            | "antigas"
            | "novo"
            | "nova"
            | "novos"
            | "novas"
            | "grande"
            | "grandes"
            | "pequeno"
            | "pequena"
            | "pequenos"
            | "pequenas"
            | "escuro"
            | "escura"
            | "escuros"
            | "escuras"
            | "claro"
            | "clara"
            | "claros"
            | "claras"
            | "correndo"
            | "andando"
            | "nadando"
            | "surfando"
            | "brincando"
            | "sorrindo"
            | "comendo"
            | "dancando"
            | "beijando"
            | "dormindo"
            | "cantando"
            | "jogando"
            | "trabalhando"
            // Adult & explicit / NSFW terms (ZERO censorship - preserved in free text query)
            | "sensual"
            | "sensuais"
            | "erotico"
            | "erotica"
            | "eroticos"
            | "eroticas"
            | "nu"
            | "nua"
            | "nus"
            | "nuas"
            | "nudez"
            | "topless"
            | "lingerie"
            | "biquini"
            | "bikini"
            | "maio"
            | "sunga"
            | "intimo"
            | "intima"
            | "intimos"
            | "intimas"
            | "decote"
            | "sexy"
    )
}

fn extract_dominant_color(padded: &str) -> Option<(String, String)> {
    let tokens: Vec<&str> = padded.split_whitespace().collect();
    for (i, tok) in tokens.iter().enumerate() {
        if let Some(val) = tok
            .strip_prefix("cor:")
            .or_else(|| tok.strip_prefix("color:"))
            && !val.is_empty()
        {
            return Some((val.to_owned(), (*tok).to_owned()));
        }
        if (*tok == "cor" || *tok == "tom")
            && let Some(next) = tokens.get(i + 1)
            && (is_known_color_word(next) || next.starts_with('#'))
        {
            return Some(((*next).to_owned(), format!("{tok} {next}")));
        }
    }
    None
}

fn extract_aspect_ratio(padded: &str) -> Option<(AspectRatioFilter, String)> {
    let tokens: Vec<&str> = padded.split_whitespace().collect();
    for tok in &tokens {
        if let Some(rest) = tok
            .strip_prefix("proporcao:")
            .or_else(|| tok.strip_prefix("aspect:"))
            && let Some((w_s, h_s)) = rest.split_once(':')
            && let (Ok(w), Ok(h)) = (w_s.parse::<u32>(), h_s.parse::<u32>())
            && w > 0
            && h > 0
        {
            let ratio_x1000 = (w.saturating_mul(1000)) / h;
            let margin = (ratio_x1000 / 10).max(50);
            return Some((
                AspectRatioFilter {
                    kind: None,
                    min_x1000: Some(ratio_x1000.saturating_sub(margin)),
                    max_x1000: Some(ratio_x1000.saturating_add(margin)),
                },
                (*tok).to_owned(),
            ));
        }
    }

    for (kw, kind) in [
        ("formato:vertical", AspectRatioKind::Portrait),
        ("formato:verticais", AspectRatioKind::Portrait),
        ("formato:retrato", AspectRatioKind::Portrait),
        ("formato:portrait", AspectRatioKind::Portrait),
        ("proporcao:vertical", AspectRatioKind::Portrait),
        ("proporcao:retrato", AspectRatioKind::Portrait),
        ("aspect:vertical", AspectRatioKind::Portrait),
        ("aspect:portrait", AspectRatioKind::Portrait),
        ("formato:horizontal", AspectRatioKind::Landscape),
        ("formato:horizontais", AspectRatioKind::Landscape),
        ("formato:paisagem", AspectRatioKind::Landscape),
        ("formato:landscape", AspectRatioKind::Landscape),
        ("proporcao:horizontal", AspectRatioKind::Landscape),
        ("proporcao:paisagem", AspectRatioKind::Landscape),
        ("aspect:horizontal", AspectRatioKind::Landscape),
        ("aspect:landscape", AspectRatioKind::Landscape),
        ("formato:quadrada", AspectRatioKind::Square),
        ("formato:quadrado", AspectRatioKind::Square),
        ("formato:square", AspectRatioKind::Square),
        ("proporcao:quadrada", AspectRatioKind::Square),
        ("aspect:square", AspectRatioKind::Square),
    ] {
        if contains_phrase(padded, kw) {
            return Some((
                AspectRatioFilter {
                    kind: Some(kind),
                    min_x1000: None,
                    max_x1000: None,
                },
                kw.to_owned(),
            ));
        }
    }
    None
}

fn start_of_day_ms(unix_ms: i64) -> i64 {
    unix_ms.div_euclid(MILLIS_PER_DAY) * MILLIS_PER_DAY
}

fn year_range_ms(year: i32) -> DateRange {
    let start_days = days_from_civil(year, 1, 1);
    let end_days = days_from_civil(year + 1, 1, 1);
    DateRange {
        start_ms: Some(start_days * MILLIS_PER_DAY),
        end_ms: Some(end_days * MILLIS_PER_DAY - 1),
    }
}

fn month_range_ms(year: i32, month: u32) -> DateRange {
    let (ny, nm) = if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    };
    let start_days = days_from_civil(year, month, 1);
    let end_days = days_from_civil(ny, nm, 1);
    DateRange {
        start_ms: Some(start_days * MILLIS_PER_DAY),
        end_ms: Some(end_days * MILLIS_PER_DAY - 1),
    }
}

/// Howard Hinnant's civil-from-days algorithm (UTC).
fn civil_from_unix_ms(unix_ms: i64) -> (i32, u32, u32) {
    let z = unix_ms.div_euclid(MILLIS_PER_DAY) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }) as i32;
    (year, m as u32, d as u32)
}

/// Howard Hinnant's days-from-civil algorithm (days since 1970-01-01 UTC).
pub fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = i64::from(year) - if month <= 2 { 1 } else { 0 };
    let m = i64::from(month);
    let d = i64::from(day);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(query: &str) -> DetailedQueryPlan {
        DeterministicQueryPlanner::new().parse_detailed(query, &PlannerContext::default())
    }

    #[test]
    fn adult_filter_is_parsed_in_pt_and_en_with_and_without_accents() {
        for (query, expected) in [
            ("adulto:sim", Some(true)),
            ("adulto:não", Some(false)),
            ("adulto:nao", Some(false)),
            ("adult:yes", Some(true)),
            ("adult:no", Some(false)),
        ] {
            let parsed = plan(query);
            assert_eq!(parsed.plan.filters.adult, expected, "query: {query}");
            assert!(
                parsed.plan.lexical_terms.is_empty(),
                "the filter token must not leak into free text: {query}"
            );
            assert!(
                parsed.plan.semantic_text.is_none(),
                "a filter-only query has no semantic text: {query}"
            );
        }
    }

    #[test]
    fn adult_filter_is_absent_by_default_and_never_censors_free_text() {
        // No filter unless the user writes the explicit `adulto:`/`adult:` token.
        assert_eq!(plan("praia").plan.filters.adult, None);
        assert_eq!(plan("mulheres sensuais").plan.filters.adult, None);

        // The bare word stays in the free-text query: no censorship.
        let free = plan("adulto na praia");
        assert_eq!(free.plan.filters.adult, None);
        assert!(free.plan.lexical_terms.iter().any(|t| t == "adulto"));
    }

    #[test]
    fn adult_filter_combines_with_other_terms() {
        let parsed = plan("adulto:sim praia");
        assert_eq!(parsed.plan.filters.adult, Some(true));
        assert_eq!(parsed.plan.semantic_text.as_deref(), Some("praia"));

        let parsed = plan("adulto:não fotos favoritas");
        assert_eq!(parsed.plan.filters.adult, Some(false));
        assert!(parsed.plan.filters.favorite_only);
    }
}
