use std::collections::HashSet;

use uv_core::RgbaImage;

use crate::ort_runtime::{blake3_weighted_projection, l2_normalize_in_place};

/// Shared cross-modal semantic subspace dimensions inside the `256d` search space (`0..224`).
pub const SHARED_SEMANTIC_DIM: usize = 224;

/// Number of interpretable OKLab / HSV / spatial / edge / texture visual descriptor dimensions.
pub const VISUAL_DESC_DIM: usize = 64;

/// Concept descriptor entry bridging multilingual PT-BR / EN vocabulary and visual image cues.
#[derive(Clone, Copy, Debug)]
pub struct SemanticConcept {
    pub id: &'static str,
    pub keywords: &'static [&'static str],
    pub cue_weights: &'static [(usize, f32)],
}

/// Multilingual PT-BR / EN visual-semantic concepts mapped to the shared visual descriptor space.
pub static SEMANTIC_CONCEPTS: &[SemanticConcept] = &[
    SemanticConcept {
        id: "beach",
        keywords: &[
            "praia", "praias", "beach", "beaches", "areia", "sand", "litoral", "costa", "beira",
            "shore", "seashore", "verao", "summer", "ilha", "island",
        ],
        cue_weights: &[(36, 0.9), (38, 1.0), (39, 0.7), (29, 0.6), (31, 0.5)],
    },
    SemanticConcept {
        id: "ocean",
        keywords: &[
            "mar",
            "oceano",
            "ocean",
            "sea",
            "agua",
            "water",
            "onda",
            "ondas",
            "wave",
            "waves",
            "piscina",
            "pool",
            "lago",
            "lake",
            "rio",
            "river",
            "cachoeira",
            "waterfall",
            "navio",
            "barco",
            "porto",
        ],
        cue_weights: &[(39, 1.0), (32, 0.9), (31, 0.8), (36, 0.5)],
    },
    SemanticConcept {
        id: "sunset",
        keywords: &[
            "por do sol",
            "pordosol",
            "sunset",
            "entardecer",
            "amanhecer",
            "sunrise",
            "crepusculo",
            "horizonte",
            "horizon",
            "dourado",
            "golden",
            "sol",
            "sun",
        ],
        cue_weights: &[(37, 1.0), (28, 0.95), (27, 0.6), (29, 0.5)],
    },
    SemanticConcept {
        id: "dog",
        keywords: &[
            "cachorro",
            "cachorros",
            "cao",
            "caes",
            "dog",
            "dogs",
            "puppy",
            "filhote",
            "pet",
            "pets",
            "animal",
            "animais",
        ],
        cue_weights: &[(41, 1.0), (42, 0.7), (43, 0.4), (28, 0.3)],
    },
    SemanticConcept {
        id: "cat",
        keywords: &[
            "gato", "gatos", "gata", "gatinho", "cat", "cats", "kitten", "felino",
        ],
        cue_weights: &[(41, 0.85), (42, 0.75), (43, 0.55)],
    },
    SemanticConcept {
        id: "nature",
        keywords: &[
            "natureza", "nature", "floresta", "forest", "mata", "selva", "jungle", "arvore",
            "arvores", "tree", "trees", "parque", "park", "jardim", "garden", "grama", "grass",
            "folha", "folhas", "flor", "flores", "flower", "girassol", "campo", "fazenda",
        ],
        cue_weights: &[(30, 1.0), (44, 0.45), (36, 0.3)],
    },
    SemanticConcept {
        id: "mountain",
        keywords: &[
            "montanha",
            "montanhas",
            "mountain",
            "mountains",
            "serra",
            "pico",
            "peak",
            "neve",
            "snow",
            "nuvem",
            "nuvens",
            "cloud",
            "clouds",
            "ceu",
            "sky",
            "trilha",
            "trail",
            "aviao",
        ],
        cue_weights: &[(36, 0.9), (32, 0.7), (34, 0.5), (44, 0.45)],
    },
    SemanticConcept {
        id: "person",
        keywords: &[
            "pessoa", "pessoas", "person", "people", "rosto", "rostos", "face", "faces", "retrato",
            "portrait", "selfie", "familia", "family", "amigo", "amigos", "friend", "crianca",
            "criancas", "child", "children", "mulher", "homem", "reuniao", "meeting", "equipe",
            "team",
        ],
        cue_weights: &[(40, 1.0), (43, 0.8), (42, 0.6)],
    },
    SemanticConcept {
        id: "document",
        keywords: &[
            "documento",
            "documentos",
            "document",
            "documents",
            "nota",
            "fiscal",
            "notafiscal",
            "fatura",
            "invoice",
            "recibo",
            "receipt",
            "boleto",
            "contrato",
            "contract",
            "pdf",
            "texto",
            "text",
            "pagina",
            "page",
            "livro",
            "livros",
            "book",
            "papel",
            "paper",
            "planilha",
            "relatorio",
            "report",
            "carta",
            "letter",
            "leitura",
        ],
        cue_weights: &[(46, 1.0), (34, 0.9), (45, 0.8), (44, 0.55)],
    },
    SemanticConcept {
        id: "code",
        keywords: &[
            "codigo",
            "code",
            "programacao",
            "programming",
            "software",
            "terminal",
            "console",
            "ide",
            "editor",
            "rust",
            "python",
            "sql",
            "javascript",
            "typescript",
            "debug",
            "bug",
            "erro",
            "error",
            "tela",
            "screen",
            "screenshot",
            "captura",
            "monitor",
            "computador",
            "computer",
            "servidor",
            "server",
        ],
        cue_weights: &[(47, 1.0), (35, 0.85), (45, 0.8), (44, 0.55)],
    },
    SemanticConcept {
        id: "car",
        keywords: &[
            "carro",
            "carros",
            "car",
            "cars",
            "veiculo",
            "vehicle",
            "automovel",
            "estrada",
            "road",
            "rodovia",
            "rua",
            "street",
            "transito",
            "traffic",
            "esportivo",
            "moto",
            "bicicleta",
            "onibus",
            "trem",
        ],
        cue_weights: &[(44, 0.75), (45, 0.6), (42, 0.65), (27, 0.45)],
    },
    SemanticConcept {
        id: "food",
        keywords: &[
            "comida",
            "food",
            "alimento",
            "jantar",
            "dinner",
            "almoco",
            "lunch",
            "cafe",
            "coffee",
            "pao",
            "bread",
            "bolo",
            "cake",
            "pizza",
            "macarrao",
            "pasta",
            "prato",
            "dish",
            "restaurante",
            "restaurant",
            "cozinha",
            "kitchen",
            "fruta",
            "fruit",
        ],
        cue_weights: &[(28, 0.75), (29, 0.75), (41, 0.6), (42, 0.65)],
    },
    SemanticConcept {
        id: "city_night",
        keywords: &[
            "noite",
            "night",
            "noturno",
            "cidade",
            "city",
            "urbano",
            "urban",
            "ponte",
            "bridge",
            "luzes",
            "lights",
            "iluminada",
            "neon",
            "show",
            "palco",
            "stage",
            "rock",
            "festa",
            "party",
            "fogueira",
        ],
        cue_weights: &[(35, 0.85), (33, 0.7), (44, 0.5), (28, 0.4)],
    },
    SemanticConcept {
        id: "color_red",
        keywords: &[
            "vermelho",
            "vermelha",
            "red",
            "crimson",
            "escarlate",
            "rubro",
        ],
        cue_weights: &[(27, 1.0)],
    },
    SemanticConcept {
        id: "color_orange",
        keywords: &["laranja", "alaranjado", "orange", "ambar", "amber"],
        cue_weights: &[(28, 1.0)],
    },
    SemanticConcept {
        id: "color_yellow",
        keywords: &["amarelo", "amarela", "yellow", "dourado", "gold"],
        cue_weights: &[(29, 1.0)],
    },
    SemanticConcept {
        id: "color_green",
        keywords: &["verde", "verdes", "green", "esmeralda", "emerald"],
        cue_weights: &[(30, 1.0)],
    },
    SemanticConcept {
        id: "color_blue",
        keywords: &["azul", "azuis", "blue", "ciano", "cyan", "turquesa"],
        cue_weights: &[(32, 0.9), (31, 0.6)],
    },
    SemanticConcept {
        id: "color_purple",
        keywords: &[
            "roxo", "roxa", "purple", "violeta", "violet", "lilac", "magenta",
        ],
        cue_weights: &[(33, 1.0)],
    },
    SemanticConcept {
        id: "color_white",
        keywords: &[
            "branco", "branca", "white", "claro", "clara", "bright", "neve",
        ],
        cue_weights: &[(34, 1.0)],
    },
    SemanticConcept {
        id: "color_dark",
        keywords: &[
            "preto", "preta", "escuro", "escura", "black", "dark", "sombra",
        ],
        cue_weights: &[(35, 1.0)],
    },
    SemanticConcept {
        id: "speech_meeting",
        keywords: &[
            "fala",
            "voz",
            "speech",
            "voice",
            "palestra",
            "lecture",
            "aula",
            "entrevista",
            "interview",
            "podcast",
            "conversa",
            "talk",
            "audio",
            "gravacao",
        ],
        cue_weights: &[(40, 0.5), (43, 0.4)],
    },
    SemanticConcept {
        id: "music_audio",
        keywords: &[
            "musica", "music", "som", "sound", "violao", "guitar", "piano", "bateria", "banda",
            "canto", "cantor", "melodia",
        ],
        cue_weights: &[(33, 0.4), (35, 0.4)],
    },
];

/// Folds common PT-BR / Latin diacritics into ASCII lowercase for accent-insensitive matching.
pub fn fold_ptbr_ascii(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        for lc in ch.to_lowercase() {
            let mapped = match lc {
                'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
                'é' | 'è' | 'ê' | 'ë' => 'e',
                'í' | 'ì' | 'î' | 'ï' => 'i',
                'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
                'ú' | 'ù' | 'û' | 'ü' => 'u',
                'ç' => 'c',
                'ñ' => 'n',
                'ý' | 'ÿ' => 'y',
                other => other,
            };
            out.push(mapped);
        }
    }
    out
}

/// Tokenizes and folds text into normalized ASCII lowercase tokens.
pub fn tokenize_normalized(input: &str) -> Vec<String> {
    fold_ptbr_ascii(input)
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|tok| !tok.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Extracts concept activation weights `0.0..=1.0` from PT-BR / EN text tokens & bigrams.
pub fn concept_activations_from_text(text: &str) -> Vec<f32> {
    let folded = fold_ptbr_ascii(text);
    let tokens = tokenize_normalized(&folded);
    let token_set: HashSet<&str> = tokens.iter().map(String::as_str).collect();
    let mut bigrams = Vec::with_capacity(tokens.len());
    for pair in tokens.windows(2) {
        bigrams.push(format!("{} {}", pair[0], pair[1]));
    }
    let mut trigrams = Vec::with_capacity(tokens.len());
    for tri in tokens.windows(3) {
        trigrams.push(format!("{} {} {}", tri[0], tri[1], tri[2]));
    }

    SEMANTIC_CONCEPTS
        .iter()
        .map(|concept| {
            let mut score = 0.0_f32;
            for &kw in concept.keywords {
                if kw.contains(' ') {
                    if bigrams.iter().any(|b| b == kw)
                        || trigrams.iter().any(|t| t == kw)
                        || folded.contains(kw)
                    {
                        score += 1.2;
                    }
                } else if token_set.contains(kw) {
                    score += 1.0;
                } else if tokens.iter().any(|t| {
                    t.len() >= 4
                        && kw.len() >= 4
                        && (t.starts_with(kw) || kw.starts_with(t.as_str()))
                }) {
                    score += 0.65;
                }
            }
            score.clamp(0.0, 1.5)
        })
        .collect()
}

/// Computes visual descriptor `[0.0..1.0]` / signed OKLab coordinates (`64d`) from an RGBA image.
pub fn extract_visual_descriptor(image: &RgbaImage) -> [f32; VISUAL_DESC_DIM] {
    let mut desc = [0.0_f32; VISUAL_DESC_DIM];
    let w = image.width as usize;
    let h = image.height as usize;
    if w == 0 || h == 0 {
        return desc;
    }

    // Subsample large images cleanly so feature extraction stays O(<= 4096) pixels (~0.1 ms).
    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);

    let mut grid_l = [0.0_f64; 9];
    let mut grid_a = [0.0_f64; 9];
    let mut grid_b = [0.0_f64; 9];
    let mut grid_cnt = [0_usize; 9];

    let mut quad_v = [0.0_f64; 4];
    let mut quad_v2 = [0.0_f64; 4];
    let mut quad_s = [0.0_f64; 4];
    let mut quad_cnt = [0_usize; 4];

    let mut c_red = 0usize;
    let mut c_orange = 0usize;
    let mut c_yellow = 0usize;
    let mut c_green = 0usize;
    let mut c_cyan = 0usize;
    let mut c_blue = 0usize;
    let mut c_purple = 0usize;
    let mut c_white = 0usize;
    let mut c_dark = 0usize;

    let mut top_sky_blue = 0usize;
    let mut top_total = 0usize;
    let mut top_warm_sunset = 0usize;
    let mut horizon_total = 0usize;
    let mut bot_sand = 0usize;
    let mut bot_total = 0usize;
    let mut water_blue = 0usize;
    let mut water_total = 0usize;
    let mut mid_skin = 0usize;
    let mut mid_fur = 0usize;
    let mut mid_total = 0usize;

    let mut center_sat_sum = 0.0_f64;
    let mut center_cnt = 0usize;
    let mut periph_sat_sum = 0.0_f64;
    let mut periph_cnt = 0usize;

    let mut total_samples = 0usize;
    let mut edge_sum = 0.0_f64;
    let mut hv_edge_sum = 0.0_f64;
    let mut diag_edge_sum = 0.0_f64;
    let mut edge_samples = 0usize;

    let mut sym_diff_sum = 0.0_f64;
    let mut sym_samples = 0usize;

    let pixel_luma = |x: usize, y: usize| -> f32 {
        let idx = (y * w + x) * 4;
        (0.299 * (image.data[idx] as f32)
            + 0.587 * (image.data[idx + 1] as f32)
            + 0.114 * (image.data[idx + 2] as f32))
            / 255.0
    };

    for y in (0..h).step_by(step_y) {
        let gy = ((y * 3) / h).min(2);
        let qy = ((y * 2) / h).min(1);
        for x in (0..w).step_by(step_x) {
            let idx = (y * w + x) * 4;
            let r = image.data[idx];
            let g = image.data[idx + 1];
            let b = image.data[idx + 2];

            let (ok_l, ok_a, ok_b) = rgb_to_oklab(r, g, b);
            let (hue, sat, val) = rgb_to_hsv(r, g, b);

            let gx = ((x * 3) / w).min(2);
            let cell = gy * 3 + gx;
            grid_l[cell] += ok_l as f64;
            grid_a[cell] += ok_a as f64;
            grid_b[cell] += ok_b as f64;
            grid_cnt[cell] += 1;

            let qx = ((x * 2) / w).min(1);
            let q = qy * 2 + qx;
            quad_v[q] += val as f64;
            quad_v2[q] += (val as f64) * (val as f64);
            quad_s[q] += sat as f64;
            quad_cnt[q] += 1;

            total_samples += 1;

            if val < 0.22 {
                c_dark += 1;
            } else if val > 0.78 && sat < 0.20 {
                c_white += 1;
            } else if sat >= 0.16 {
                if !(18.0..340.0).contains(&hue) {
                    c_red += 1;
                } else if (18.0..44.0).contains(&hue) {
                    c_orange += 1;
                } else if (44.0..72.0).contains(&hue) {
                    c_yellow += 1;
                } else if (72.0..162.0).contains(&hue) {
                    c_green += 1;
                } else if (162.0..198.0).contains(&hue) {
                    c_cyan += 1;
                } else if (198.0..260.0).contains(&hue) {
                    c_blue += 1;
                } else if (260.0..340.0).contains(&hue) {
                    c_purple += 1;
                }
            }

            if y * 3 < h {
                top_total += 1;
                if sat >= 0.14 && (185.0..258.0).contains(&hue) && val >= 0.25 {
                    top_sky_blue += 1;
                }
            }
            if y * 2 < h {
                horizon_total += 1;
                if sat >= 0.22 && (hue < 48.0 || hue >= 338.0) && val >= 0.25 {
                    top_warm_sunset += 1;
                }
            }
            if y * 3 >= h {
                water_total += 1;
                if sat >= 0.18 && (165.0..255.0).contains(&hue) && val >= 0.18 {
                    water_blue += 1;
                }
            }
            if y * 3 >= 2 * h {
                bot_total += 1;
                if (22.0..60.0).contains(&hue) && (0.12..=0.72).contains(&sat) && val >= 0.40 {
                    bot_sand += 1;
                }
            }
            if y * 5 >= h && y * 5 < 4 * h && x * 5 >= w && x * 5 < 4 * w {
                mid_total += 1;
                if is_skin_rgb(r, g, b) {
                    mid_skin += 1;
                }
                if (16.0..46.0).contains(&hue) && sat >= 0.18 && (0.18..=0.82).contains(&val) {
                    mid_fur += 1;
                }
            }

            if x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4 {
                center_sat_sum += sat as f64;
                center_cnt += 1;
            } else {
                periph_sat_sum += sat as f64;
                periph_cnt += 1;
            }

            if x + step_x < w && y + step_y < h {
                let l00 = pixel_luma(x, y);
                let l10 = pixel_luma(x + step_x, y);
                let l01 = pixel_luma(x, y + step_y);
                let l11 = pixel_luma(x + step_x, y + step_y);
                let gx_val = (l10 - l00).abs();
                let gy_val = (l01 - l00).abs();
                let gd_val = ((l11 - l00).abs() + (l10 - l01).abs()) * 0.5;
                let mag = (gx_val + gy_val).min(1.0);
                edge_sum += mag as f64;
                hv_edge_sum += (gx_val + gy_val) as f64;
                diag_edge_sum += gd_val as f64;
                edge_samples += 1;
            }

            if x < w / 2 {
                let mirror_x = w - 1 - x;
                let l_here = pixel_luma(x, y);
                let l_mir = pixel_luma(mirror_x, y);
                sym_diff_sum += (l_here - l_mir).abs() as f64;
                sym_samples += 1;
            }
        }
    }

    let tot = total_samples.max(1) as f32;
    for c in 0..9 {
        let n = grid_cnt[c].max(1) as f64;
        desc[c * 3] = (grid_l[c] / n) as f32;
        desc[c * 3 + 1] = ((grid_a[c] / n) * 2.5).clamp(-1.0, 1.0) as f32;
        desc[c * 3 + 2] = ((grid_b[c] / n) * 2.5).clamp(-1.0, 1.0) as f32;
    }

    let white_frac = (c_white as f32) / tot;
    let dark_frac = (c_dark as f32) / tot;

    desc[27] = (c_red as f32) / tot;
    desc[28] = (c_orange as f32) / tot;
    desc[29] = (c_yellow as f32) / tot;
    desc[30] = (c_green as f32) / tot;
    desc[31] = (c_cyan as f32) / tot;
    desc[32] = (c_blue as f32) / tot;
    desc[33] = (c_purple as f32) / tot;
    desc[34] = white_frac;
    desc[35] = dark_frac;

    desc[36] = (top_sky_blue as f32) / (top_total.max(1) as f32);
    desc[37] = (top_warm_sunset as f32) / (horizon_total.max(1) as f32);
    desc[38] = (bot_sand as f32) / (bot_total.max(1) as f32);
    desc[39] = (water_blue as f32) / (water_total.max(1) as f32);
    desc[40] = (mid_skin as f32) / (mid_total.max(1) as f32);
    desc[41] = (mid_fur as f32) / (mid_total.max(1) as f32);

    let c_sat = (center_sat_sum / (center_cnt.max(1) as f64)) as f32;
    let p_sat = (periph_sat_sum / (periph_cnt.max(1) as f64)) as f32;
    desc[42] = (c_sat - p_sat + 0.5).clamp(0.0, 1.0);

    let sym = if sym_samples > 0 {
        (1.0 - (sym_diff_sum / (sym_samples as f64)) * 2.0).clamp(0.0, 1.0) as f32
    } else {
        0.5
    };
    desc[43] = sym;

    let edge_density = if edge_samples > 0 {
        ((edge_sum / (edge_samples as f64)) * 3.0).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let hv_ratio = if hv_edge_sum + diag_edge_sum > 1e-5 {
        (hv_edge_sum / (hv_edge_sum + diag_edge_sum + 1e-5)).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    desc[44] = edge_density;
    desc[45] = hv_ratio;

    // Document score: bright white paper background + high sharp rectilinear edge transitions.
    desc[46] =
        (white_frac * (0.3 + 0.7 * edge_density) * (0.4 + 0.6 * hv_ratio) * 1.4).clamp(0.0, 1.0);
    // Code/terminal score: dark background + high sharp rectilinear edge transitions.
    desc[47] =
        (dark_frac * (0.3 + 0.7 * edge_density) * (0.4 + 0.6 * hv_ratio) * 1.4).clamp(0.0, 1.0);

    for q in 0..4 {
        let n = quad_cnt[q].max(1) as f64;
        let mv = quad_v[q] / n;
        let ms = quad_s[q] / n;
        let var = ((quad_v2[q] / n) - mv * mv).max(0.0).sqrt();
        desc[48 + q * 4] = mv as f32;
        desc[48 + q * 4 + 1] = ms as f32;
        desc[48 + q * 4 + 2] = (var * 2.5).clamp(0.0, 1.0) as f32;
        desc[48 + q * 4 + 3] = ((mv - 0.5) * (ms + 0.25)).clamp(-1.0, 1.0) as f32;
    }

    desc
}

/// Computes visual concept activations directly from a 64d visual descriptor.
pub fn concept_activations_from_visual(desc: &[f32; VISUAL_DESC_DIM]) -> Vec<f32> {
    SEMANTIC_CONCEPTS
        .iter()
        .map(|concept| {
            let mut sum = 0.0_f32;
            let mut wsum = 0.0_f32;
            for &(idx, w) in concept.cue_weights {
                if idx < VISUAL_DESC_DIM {
                    sum += desc[idx].max(0.0) * w;
                    wsum += w;
                }
            }
            if wsum > 0.0 {
                (sum / wsum).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

/// Reconstructs an expected 64d visual descriptor from matched PT-BR / EN concept weights.
pub fn visual_descriptor_from_concepts(activations: &[f32]) -> [f32; VISUAL_DESC_DIM] {
    let mut desc = [0.0_f32; VISUAL_DESC_DIM];
    let mut total_w = 0.0_f32;
    for (concept, &act) in SEMANTIC_CONCEPTS.iter().zip(activations.iter()) {
        if act <= 0.0 {
            continue;
        }
        total_w += act;
        for &(idx, w) in concept.cue_weights {
            if idx < VISUAL_DESC_DIM {
                desc[idx] += act * w;
            }
        }
    }
    if total_w > 0.0 {
        for v in &mut desc {
            *v = (*v / total_w).clamp(0.0, 1.0);
        }
    }
    desc
}

/// Projects visual descriptors (`0..64`) + semantic concept activations into the shared `224d`
/// cross-modal subspace using deterministic orthonormal basis expansion.
pub fn project_shared_semantic_subspace(
    desc: &[f32; VISUAL_DESC_DIM],
    concepts: &[f32],
    residual_tokens: Option<&str>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; SHARED_SEMANTIC_DIM];

    // 1. Direct interpretable visual cues in dims 0..64 (weight 0.85).
    for i in 0..VISUAL_DESC_DIM {
        out[i] += desc[i] * 0.85;
    }

    // 2. Semantic concept axes in dims 64..224: assign orthogonal deterministic patterns
    //    per concept so aligned PT-BR/EN text and matching visual cues reinforce cleanly.
    let concept_dims = SHARED_SEMANTIC_DIM - VISUAL_DESC_DIM;
    let stride = (concept_dims / SEMANTIC_CONCEPTS.len().max(1)).max(3);
    for (c_idx, &act) in concepts.iter().enumerate() {
        if act <= 1e-4 {
            continue;
        }
        let base = VISUAL_DESC_DIM + ((c_idx * stride) % concept_dims);
        for offset in 0..stride {
            let slot = VISUAL_DESC_DIM + ((base - VISUAL_DESC_DIM + offset) % concept_dims);
            let sign = if ((c_idx + offset) & 1) == 0 {
                1.0
            } else {
                0.75
            };
            out[slot] += act * 1.35 * sign;
        }
    }

    // 3. Optional normalized token projection for out-of-vocabulary queries/filenames.
    if let Some(text) = residual_tokens {
        let folded = fold_ptbr_ascii(text);
        let tokens = tokenize_normalized(&folded);
        if !tokens.is_empty() {
            let mut feats: Vec<(&[u8], f32)> = Vec::with_capacity(tokens.len());
            for tok in &tokens {
                feats.push((tok.as_bytes(), 1.0));
            }
            let concept_energy: f32 = concepts.iter().copied().sum();
            let lex_weight = if concept_energy > 0.25 { 0.22 } else { 0.90 };
            let lex_vec =
                blake3_weighted_projection("uv.gemma2.shared.lex.v1", &feats, SHARED_SEMANTIC_DIM);
            for (dst, &src) in out.iter_mut().zip(lex_vec.iter()) {
                *dst += src * lex_weight;
            }
        }
    }

    let _ = l2_normalize_in_place(&mut out);
    out
}

/// Converts 8-bit sRGB to perceptual OKLab `(L, a, b)`.
pub fn rgb_to_oklab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let lr = srgb_to_linear((r as f32) / 255.0);
    let lg = srgb_to_linear((g as f32) / 255.0);
    let lb = srgb_to_linear((b as f32) / 255.0);

    let l = (0.412_221_46 * lr + 0.536_332_55 * lg + 0.051_445_995 * lb).cbrt();
    let m = (0.211_903_5 * lr + 0.680_699_5 * lg + 0.107_396_96 * lb).cbrt();
    let s = (0.088_302_46 * lr + 0.281_718_85 * lg + 0.629_978_7 * lb).cbrt();

    let ok_l = 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s;
    let ok_a = 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s;
    let ok_b = 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s;
    (ok_l, ok_a, ok_b)
}

/// Converts 8-bit RGB to `(H in 0..360, S in 0..1, V in 0..1)`.
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = (r as f32) / 255.0;
    let gf = (g as f32) / 255.0;
    let bf = (b as f32) / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let hue = if delta <= 1e-6 {
        0.0
    } else if (max - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if (max - gf).abs() < 1e-6 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };

    let sat = if max <= 1e-6 { 0.0 } else { delta / max };
    (hue, sat, max)
}

/// Checks whether an sRGB pixel falls within broad human skin-tone bounds (YCbCr + RGB).
pub fn is_skin_rgb(r: u8, g: u8, b: u8) -> bool {
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;
    let cb = 128.0 - 0.168_736 * rf - 0.331_264 * gf + 0.5 * bf;
    let cr = 128.0 + 0.5 * rf - 0.418_688 * gf - 0.081_312 * bf;
    let ycbcr_skin = (77.0..=127.0).contains(&cb) && (133.0..=178.0).contains(&cr);
    let warm_rgb = r > 80 && g > 35 && b > 18 && r > g && r > b && (r - g) > 10;
    ycbcr_skin && warm_rgb
}

/// Fraction of the central image region covered by [`is_skin_rgb`] pixels, in `0.0..=1.0`.
///
/// This is the same skin cue already used as descriptor dimension 40 of
/// [`extract_visual_descriptor`]: the central 60% box is subsampled so the cost stays O(4096)
/// pixels. It is a **corroborating** cue only: the local adult score (F3.8) never derives
/// adult evidence from skin proportion alone.
pub fn skin_ratio(image: &RgbaImage) -> f32 {
    let w = image.width as usize;
    let h = image.height as usize;
    if w == 0 || h == 0 {
        return 0.0;
    }
    let step_x = (w / 64).max(1);
    let step_y = (h / 64).max(1);
    let mut total = 0usize;
    let mut skin = 0usize;
    for y in (0..h).step_by(step_y) {
        if y * 5 < h || y * 5 >= 4 * h {
            continue;
        }
        for x in (0..w).step_by(step_x) {
            if x * 5 < w || x * 5 >= 4 * w {
                continue;
            }
            let idx = (y * w + x) * 4;
            total += 1;
            if is_skin_rgb(image.data[idx], image.data[idx + 1], image.data[idx + 2]) {
                skin += 1;
            }
        }
    }
    if total == 0 {
        return 0.0;
    }
    (skin as f32 / total as f32).clamp(0.0, 1.0)
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}
