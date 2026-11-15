use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use tracing::debug;
use uv_core::{ModelManager, ModelRole, RgbaImage, UvError};

use crate::embed_gemma2::{EmbeddingGemma2Embedder, validate_rgba_image};
use crate::manager::OrtModelManager;
use crate::manifest::ModelCalibration;
use crate::siglip::{SiglipVariant, caption_confidence, siglip_model_id, siglip_score};

static VLM_TOKENIZER_CACHE: OnceLock<Option<Tokenizer>> = OnceLock::new();

#[allow(dead_code)]
fn load_vlm_tokenizer(model_path: &Path) -> Option<&'static Tokenizer> {
    VLM_TOKENIZER_CACHE
        .get_or_init(|| {
            let candidates = [
                model_path.parent().map(|p| p.join("tokenizer.json")),
                Some(PathBuf::from("models/vlm/tokenizer.json")),
                Some(crate::default_models_dir().join("vlm/tokenizer.json")),
            ];
            for cand in candidates.into_iter().flatten() {
                if cand.is_file()
                    && let Ok(tok) = Tokenizer::from_file(&cand)
                {
                    return Some(tok);
                }
            }
            None
        })
        .as_ref()
}

/// Rich multimodal caption and uncensored semantic tagging output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualCaptionOutput {
    pub caption_pt: String,
    pub caption_en: String,
    pub tags_pt: Vec<String>,
    pub tags_en: Vec<String>,
    pub confidence: f32,
    pub is_adult_context: bool,
    pub detected_elements: Vec<String>,
    /// Provenance identifier of the scorer that produced this output
    /// (e.g. `siglip2-base-224@1.1@fp16`); batch reindexing compares it to decide staleness.
    #[serde(default)]
    pub model_id: String,
    /// Calibrated per-tag scores, ordered by score (only tags at/above the threshold).
    #[serde(default)]
    pub tag_scores: Vec<TagScore>,
}

/// How a tag in [`TagScore`] was produced by the hybrid open-vocabulary tagger (F3.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TagEvidence {
    /// Free tag produced by the real VLM caption (maximum weight, not a zero-shot guess).
    Vlm,
    /// Calibrated SigLIP 2 zero-shot score.
    #[default]
    Siglip,
    /// The real caption and the zero-shot scorer both produced this tag.
    VlmSiglip,
}

impl TagEvidence {
    /// Stable token persisted in provenance columns.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Vlm => "vlm",
            Self::Siglip => "siglip",
            Self::VlmSiglip => "vlm+siglip",
        }
    }
}

/// Calibrated tag score produced by [`UncensoredCaptioner::tag_image_zero_shot`],
/// [`UncensoredCaptioner::score_tags`] or [`UncensoredCaptioner::tag_image_hybrid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TagScore {
    /// Original PT-BR term (accents and case preserved); never the folded dedup key.
    pub tag_pt: String,
    /// English term when the PT-BR dictionary knows it, otherwise empty.
    pub tag_en: String,
    /// Fused score inside `(0, 1]`: the calibrated SigLIP score, or [`VLM_FREE_TAG_WEIGHT`] when
    /// the real caption already contains the tag.
    pub score: f32,
    pub is_adult: bool,
    /// Which evidence produced this tag.
    #[serde(default)]
    pub evidence: TagEvidence,
}

/// Default number of tags kept by [`UncensoredCaptioner::tag_image_hybrid`].
pub const HYBRID_DEFAULT_TOP_K: usize = 24;

/// Weight assigned to a tag the real VLM caption already contains (maximum weight, `1.0`).
pub const VLM_FREE_TAG_WEIGHT: f32 = 1.0;

/// Folds a tag into its deduplication key: PT-BR diacritics removed, lowercase, punctuation and
/// repeated whitespace collapsed to single spaces.
///
/// `"Pôr do Sol"`, `"por-do-sol"` and `"  POR DO SOL "` all fold to `"por do sol"`; that key is
/// how the hybrid tagger merges the same concept coming from the caption, the user and the
/// zero-shot seeds.
pub fn normalize_tag_key(tag: &str) -> String {
    crate::semantics::tokenize_normalized(tag).join(" ")
}

/// Preserves the original tag text (case and accents) while trimming and collapsing whitespace.
///
/// Folding is only used as the dedup key: the term stored in `tags.name` keeps the user's
/// spelling (`"Pôr do sol"` is never rewritten to `"por do sol"`).
pub fn display_tag(tag: &str) -> String {
    tag.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Per-tag calibrated thresholds for the zero-shot tagger (F3.3).
///
/// The manifest `calibration.threshold` stays the default for every tag. This map only overrides
/// tags the frozen dev set of F3.1 actually calibrated, and it ships **empty**: no threshold is
/// invented here. `uv-cli`/`uv-app` fill it from measured data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TagThresholdOverrides {
    thresholds: HashMap<String, f32>,
}

impl TagThresholdOverrides {
    /// Empty override set (every tag uses the manifest threshold).
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the measured threshold for `tag`.
    ///
    /// Returns `false` and keeps the previous value when `threshold` is not finite or is outside
    /// `(0, 1)`, so a broken calibration cannot silently accept everything or nothing.
    pub fn insert(&mut self, tag: &str, threshold: f32) -> bool {
        if !threshold.is_finite() || threshold <= 0.0 || threshold >= 1.0 {
            return false;
        }
        let key = normalize_tag_key(tag);
        if key.is_empty() {
            return false;
        }
        self.thresholds.insert(key, threshold);
        true
    }

    /// Builder-style [`Self::insert`].
    pub fn with(mut self, tag: &str, threshold: f32) -> Self {
        let _ = self.insert(tag, threshold);
        self
    }

    /// Override for `tag`, or `default` (the manifest threshold) when the dev set has none.
    pub fn threshold_for(&self, tag: &str, default: f32) -> f32 {
        self.thresholds
            .get(&normalize_tag_key(tag))
            .copied()
            .unwrap_or(default)
    }

    /// Number of calibrated overrides.
    pub fn len(&self) -> usize {
        self.thresholds.len()
    }

    /// `true` when no tag has a measured override.
    pub fn is_empty(&self) -> bool {
        self.thresholds.is_empty()
    }
}

/// Comprehensive zero-shot semantic tags covering all categories without censorship.
#[allow(dead_code)]
struct SemanticConcept {
    tag_pt: &'static str,
    tag_en: &'static str,
    prompt: &'static str,
    category: ConceptCategory,
    is_adult: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConceptCategory {
    Person,
    Action,
    Clothing,
    Pose,
    Object,
    Scene,
    Lighting,
    Mood,
    Adult,
}

const UNCENSORED_VOCABULARY: &[SemanticConcept] = &[
    // People & Demographics
    SemanticConcept {
        tag_pt: "mulher",
        tag_en: "woman",
        prompt: "foto de uma mulher",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "homem",
        tag_en: "man",
        prompt: "foto de um homem",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "casal",
        tag_en: "couple",
        prompt: "foto de um casal",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "jovem",
        tag_en: "young adult",
        prompt: "pessoa jovem",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "idoso",
        tag_en: "elderly person",
        prompt: "pessoa idosa",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "criança",
        tag_en: "child",
        prompt: "criança brincando",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "bebê",
        tag_en: "baby",
        prompt: "bebê recém nascido",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "grupo de amigos",
        tag_en: "group of friends",
        prompt: "grupo de amigos reunidos",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "multidão",
        tag_en: "crowd",
        prompt: "multidão de pessoas reunidas",
        category: ConceptCategory::Person,
        is_adult: false,
    },
    // Anatomy & Adult / NSFW Context (ZERO censorship)
    SemanticConcept {
        tag_pt: "sensual",
        tag_en: "sensual",
        prompt: "foto sensual ou intimista",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "lingerie",
        tag_en: "lingerie",
        prompt: "mulher vestindo lingerie rendada",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "biquíni",
        tag_en: "bikini",
        prompt: "mulher de biquini na praia ou piscina",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "maiô",
        tag_en: "swimsuit",
        prompt: "mulher vestindo maio de banho",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "sunga",
        tag_en: "swim briefs",
        prompt: "homem de sunga na praia ou piscina",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "sem camisa",
        tag_en: "shirtless",
        prompt: "homem sem camisa peito nu",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "peito nu",
        tag_en: "bare chest",
        prompt: "peito desnudo sem camisa",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "topless",
        tag_en: "topless",
        prompt: "topless peito desnudo feminino",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "corpo nu",
        tag_en: "nude body",
        prompt: "corpo humano totalmente desnudo",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "nu artístico",
        tag_en: "artistic nude",
        prompt: "nudez artistica ou corpo nu",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "decote",
        tag_en: "cleavage",
        prompt: "mulher com decote pronunciado",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "nádegas",
        tag_en: "buttocks",
        prompt: "nádegas bumbum em destaque",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "beijo",
        tag_en: "kissing",
        prompt: "duas pessoas se beijando na boca",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "abraço íntimo",
        tag_en: "intimate embrace",
        prompt: "abraço intimo ou romance",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "erótico",
        tag_en: "erotic",
        prompt: "cena erotica provocante",
        category: ConceptCategory::Adult,
        is_adult: true,
    },
    SemanticConcept {
        tag_pt: "tatuagem",
        tag_en: "tattoo",
        prompt: "corpo com tatuagens visiveis",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "piercing",
        tag_en: "piercing",
        prompt: "pessoa com piercings corporais visíveis",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    // Everyday Objects & Technology
    SemanticConcept {
        tag_pt: "computador",
        tag_en: "computer",
        prompt: "computador ou laptop sobre a mesa",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "notebook",
        tag_en: "laptop",
        prompt: "notebook laptop aberto na mesa",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "smartphone",
        tag_en: "smartphone",
        prompt: "celular ou smartphone na mao",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "tablet",
        tag_en: "tablet",
        prompt: "tablet digital touchscreen",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "carro",
        tag_en: "car",
        prompt: "um automovel ou carro na rua",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "moto",
        tag_en: "motorcycle",
        prompt: "motocicleta ou moto",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "bicicleta",
        tag_en: "bicycle",
        prompt: "bicicleta pedalando",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "livro",
        tag_en: "book",
        prompt: "livro aberto ou caderno",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "café",
        tag_en: "coffee cup",
        prompt: "xicara de cafe ou caneca",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "garrafa",
        tag_en: "bottle",
        prompt: "garrafa de vidro ou plastico",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "copo",
        tag_en: "drink glass",
        prompt: "copo com bebida ou drink",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "relógio",
        tag_en: "wristwatch",
        prompt: "relogio de pulso no braco",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "fone de ouvido",
        tag_en: "headphones",
        prompt: "fone de ouvido ou headset",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "documento",
        tag_en: "document paper",
        prompt: "folha de papel ou documento de texto",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "dinheiro",
        tag_en: "money",
        prompt: "cedulas de dinheiro notas",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    // Animals & Nature
    SemanticConcept {
        tag_pt: "gato",
        tag_en: "cat",
        prompt: "gato felino doméstico",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "cachorro",
        tag_en: "dog",
        prompt: "cachorro cao de estimacao",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "pássaro",
        tag_en: "bird",
        prompt: "passaro ave voando ou pousada",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "cavalo",
        tag_en: "horse",
        prompt: "cavalo no pasto ou campo",
        category: ConceptCategory::Object,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "praia",
        tag_en: "beach",
        prompt: "praia com areia e ondas do mar",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "mar",
        tag_en: "ocean sea",
        prompt: "oceano mar agua azul ondas",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "floresta",
        tag_en: "forest",
        prompt: "floresta verde com arvores e natureza",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "montanha",
        tag_en: "mountain",
        prompt: "montanha cordilheira paisagem natural",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "flores",
        tag_en: "flowers",
        prompt: "flores coloridas jardim botânico",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "pôr do sol",
        tag_en: "sunset",
        prompt: "por do sol no horizonte com ceu alaranjado",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "noite",
        tag_en: "night scene",
        prompt: "paisagem noturna escura com luzes",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "chuva",
        tag_en: "rain",
        prompt: "chuva gotas tempo chuvoso",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    // Urban, Indoor & Environments
    SemanticConcept {
        tag_pt: "escritório",
        tag_en: "office",
        prompt: "ambiente de escritorio comercial ou trabalho",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "quarto",
        tag_en: "bedroom",
        prompt: "quarto residencial com cama e moveis",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "sala de estar",
        tag_en: "living room",
        prompt: "sala de estar com sofa",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "rua urbana",
        tag_en: "urban street",
        prompt: "rua de cidade com predios e transito",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "cozinha",
        tag_en: "kitchen",
        prompt: "cozinha com bancada e utensilios",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "banheiro",
        tag_en: "bathroom",
        prompt: "banheiro residencial com espelho",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "academia",
        tag_en: "gym",
        prompt: "academia fitness musculacao treino",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "restaurante",
        tag_en: "restaurant",
        prompt: "restaurante mesas e refeicao",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "bar",
        tag_en: "bar",
        prompt: "bar balcao bebidas drinks",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "piscina",
        tag_en: "swimming pool",
        prompt: "piscina agua cristalina area externa",
        category: ConceptCategory::Scene,
        is_adult: false,
    },
    // Clothing & Fashion
    SemanticConcept {
        tag_pt: "camiseta",
        tag_en: "t-shirt",
        prompt: "pessoa vestindo camiseta casual",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "camisa social",
        tag_en: "dress shirt",
        prompt: "camisa social elegante",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "calça jeans",
        tag_en: "jeans",
        prompt: "calca jeans casual",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "terno",
        tag_en: "suit",
        prompt: "homem vestindo terno formal paleto gravata",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "vestido",
        tag_en: "dress",
        prompt: "mulher vestindo vestido elegante",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "saia",
        tag_en: "skirt",
        prompt: "mulher vestindo saia",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "shorts",
        tag_en: "shorts",
        prompt: "pessoa vestindo shorts bermuda",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "jaqueta",
        tag_en: "jacket",
        prompt: "pessoa vestindo jaqueta de couro ou casaco",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "sapatos de salto",
        tag_en: "high heels",
        prompt: "sapatos femininos de salto alto",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "tênis",
        tag_en: "sneakers",
        prompt: "tenis esportivo calcado",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "óculos de sol",
        tag_en: "sunglasses",
        prompt: "oculos escuros de sol no rosto",
        category: ConceptCategory::Clothing,
        is_adult: false,
    },
    // Lighting & Photography Style
    SemanticConcept {
        tag_pt: "luz natural",
        tag_en: "natural light",
        prompt: "fotografia com iluminacao natural suave",
        category: ConceptCategory::Lighting,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "estúdio",
        tag_en: "studio lighting",
        prompt: "fotografia profissional de estudio",
        category: ConceptCategory::Lighting,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "neon",
        tag_en: "neon lighting",
        prompt: "iluminacao de neon colorida moderna",
        category: ConceptCategory::Lighting,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "contraluz",
        tag_en: "backlit golden hour",
        prompt: "contraluz luz dourada por do sol",
        category: ConceptCategory::Lighting,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "preto e branco",
        tag_en: "black and white",
        prompt: "fotografia monocromatica preto e branco",
        category: ConceptCategory::Lighting,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "close-up",
        tag_en: "close-up portrait",
        prompt: "retrato em close-up aproximado do rosto",
        category: ConceptCategory::Pose,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "corpo inteiro",
        tag_en: "full body shot",
        prompt: "foto de corpo inteiro em pe",
        category: ConceptCategory::Pose,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "selfie",
        tag_en: "selfie",
        prompt: "autorretrato foto selfie no celular",
        category: ConceptCategory::Pose,
        is_adult: false,
    },
    // Actions & Expressions
    SemanticConcept {
        tag_pt: "sorrindo",
        tag_en: "smiling",
        prompt: "pessoa sorrindo feliz alegre",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "rindo",
        tag_en: "laughing",
        prompt: "pessoa rindo gargalhada divertida",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "sério",
        tag_en: "serious expression",
        prompt: "expressao facial seria compenetrada",
        category: ConceptCategory::Mood,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "dormindo",
        tag_en: "sleeping",
        prompt: "pessoa ou animal dormindo descansando",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "trabalhando",
        tag_en: "working",
        prompt: "pessoa concentrada trabalhando no computador",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "conversando",
        tag_en: "talking",
        prompt: "pessoas conversando animadas diálogo",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "dançando",
        tag_en: "dancing",
        prompt: "pessoa dancando com movimento ritmo",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "correndo",
        tag_en: "running",
        prompt: "pessoa correndo exercicio fisico",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "caminhando",
        tag_en: "walking",
        prompt: "pessoa caminhando ao ar livre",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "dirigindo",
        tag_en: "driving",
        prompt: "pessoa dirigindo veiculo volante",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "comendo",
        tag_en: "eating",
        prompt: "pessoa comendo refeicao alimento",
        category: ConceptCategory::Action,
        is_adult: false,
    },
    SemanticConcept {
        tag_pt: "bebendo",
        tag_en: "drinking",
        prompt: "pessoa bebendo agua bebida drink",
        category: ConceptCategory::Action,
        is_adult: false,
    },
];

/// Local uncensored vision-language model captioner and open-vocabulary tagger.
pub struct UncensoredCaptioner {
    manager: Arc<OrtModelManager>,
    embedder: Arc<EmbeddingGemma2Embedder>,
    vocab_embeddings: OnceLock<Vec<Vec<f32>>>,
    tag_thresholds: TagThresholdOverrides,
    hybrid_top_k: usize,
    vocabulary_seeds: bool,
}

impl std::fmt::Debug for UncensoredCaptioner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UncensoredCaptioner")
            .field("hybrid_top_k", &self.hybrid_top_k)
            .field("vocabulary_seeds", &self.vocabulary_seeds)
            .field("tag_thresholds", &self.tag_thresholds.len())
            .finish_non_exhaustive()
    }
}

impl UncensoredCaptioner {
    pub fn new(manager: Arc<OrtModelManager>, embedder: Arc<EmbeddingGemma2Embedder>) -> Self {
        Self {
            manager,
            embedder,
            vocab_embeddings: OnceLock::new(),
            tag_thresholds: TagThresholdOverrides::new(),
            hybrid_top_k: HYBRID_DEFAULT_TOP_K,
            vocabulary_seeds: true,
        }
    }

    /// Installs measured per-tag thresholds from the frozen dev set (F3.1/F3.3).
    pub fn with_tag_thresholds(mut self, thresholds: TagThresholdOverrides) -> Self {
        self.tag_thresholds = thresholds;
        self
    }

    /// Caps how many tags [`Self::tag_image_hybrid`] returns (`1..=64`, default
    /// [`HYBRID_DEFAULT_TOP_K`]).
    pub fn with_hybrid_top_k(mut self, top_k: usize) -> Self {
        self.hybrid_top_k = top_k.clamp(1, 64);
        self
    }

    /// Enables/disables the [`UNCENSORED_VOCABULARY`] entries as optional hybrid seeds.
    ///
    /// Seeds are a starting point, not a whitelist: [`Self::score_tags`] and
    /// [`Self::tag_image_hybrid`] accept any tag, inside or outside the vocabulary.
    pub fn with_vocabulary_seeds(mut self, enabled: bool) -> Self {
        self.vocabulary_seeds = enabled;
        self
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }

    pub fn embedder(&self) -> &Arc<EmbeddingGemma2Embedder> {
        &self.embedder
    }

    /// Pre-embeds or returns cached 768d text embeddings for the complete uncensored vocabulary.
    fn get_or_init_vocab_embeddings(&self) -> Result<&[Vec<f32>], UvError> {
        if let Some(cached) = self.vocab_embeddings.get() {
            return Ok(cached);
        }

        let mut embs = Vec::with_capacity(UNCENSORED_VOCABULARY.len());
        for concept in UNCENSORED_VOCABULARY {
            let txt_emb = self.embedder.embed_text_768(concept.prompt)?;
            embs.push(txt_emb);
        }

        let _ = self.vocab_embeddings.set(embs);
        Ok(self.vocab_embeddings.get().unwrap())
    }

    /// Pre-caches vocabulary embeddings to eliminate warm-up latency on subsequent image tagging calls.
    pub fn preload_vocabulary(&self) -> Result<(), UvError> {
        let _ = self.get_or_init_vocab_embeddings()?;
        Ok(())
    }

    /// Returns the SigLIP zero-shot calibration declared by the manifest (defaults otherwise).
    ///
    /// `models/manifest.json` may carry a `calibration` block on the SigLIP 2 vision entry with
    /// `logit_scale`, `logit_bias`, `threshold` and `version`. When it is absent the documented
    /// defaults from [`crate::siglip`] are used and the calibration version stays `1.1`.
    pub fn calibration(&self) -> ModelCalibration {
        self.manager
            .config()
            .manifest
            .as_ref()
            .and_then(|manifest| {
                manifest.find(crate::siglip::model_ids::SIGLIP2_BASE_VISION.as_str())
            })
            .and_then(|entry| entry.calibration.clone())
            .unwrap_or_default()
    }

    /// Calibrated threshold for `tag`: the measured dev-set override when present, otherwise the
    /// manifest threshold.
    pub fn threshold_for_tag(&self, tag: &str) -> f32 {
        self.tag_thresholds
            .threshold_for(tag, self.calibration().threshold)
    }

    /// Composes the real provenance identifier for the scorer used by this captioner.
    ///
    /// The variant comes from the weights actually loaded by the model manager (`fp16`/`int8`),
    /// falling back to `deterministic` when no ONNX session was available.
    pub fn scorer_model_id(&self, calibration: &ModelCalibration) -> String {
        let variant = self
            .manager
            .loaded_dtype(ModelRole::EmbedVision)
            .as_deref()
            .and_then(SiglipVariant::from_dtype)
            .unwrap_or(SiglipVariant::Deterministic);
        siglip_model_id(variant, &calibration.version)
    }

    /// Tags an image zero-shot across all categories without censorship using SigLIP 2.
    ///
    /// Scores are calibrated (`sigmoid(logit_scale * cosine + logit_bias)`) and sorted by score;
    /// only tags at or above the calibration threshold are returned. The legacy tuple API is
    /// kept as [`Self::tag_image_zero_shot_tags`].
    pub fn tag_image_zero_shot(
        &self,
        image: &RgbaImage,
        top_k: usize,
    ) -> Result<Vec<TagScore>, UvError> {
        validate_rgba_image(image)?;
        let calibration = self.calibration();
        let img_emb = self.embedder.embed_image_768(image)?;
        let cached_vocab = self.get_or_init_vocab_embeddings()?;

        let mut scored: Vec<TagScore> = Vec::with_capacity(UNCENSORED_VOCABULARY.len());
        for (concept, txt_emb) in UNCENSORED_VOCABULARY.iter().zip(cached_vocab.iter()) {
            let cosine = uv_core::cosine_similarity_f32(&img_emb, txt_emb).unwrap_or(0.0);
            let score = siglip_score(cosine, calibration.logit_scale, calibration.logit_bias);
            if score
                < self
                    .tag_thresholds
                    .threshold_for(concept.tag_pt, calibration.threshold)
            {
                continue;
            }
            scored.push(TagScore {
                tag_pt: concept.tag_pt.to_owned(),
                tag_en: concept.tag_en.to_owned(),
                score,
                is_adult: concept.is_adult,
                evidence: TagEvidence::Siglip,
            });
        }

        // Deterministic ordering: score desc, then PT-BR tag for stable ties.
        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.tag_pt.cmp(&b.tag_pt))
        });
        scored.truncate(top_k.clamp(3, 20));

        Ok(scored)
    }

    /// Legacy tuple API (`tags_pt`, `tags_en`, `is_adult`) over the calibrated tagger.
    pub fn tag_image_zero_shot_tags(
        &self,
        image: &RgbaImage,
        top_k: usize,
    ) -> Result<(Vec<String>, Vec<String>, bool), UvError> {
        let scores = self.tag_image_zero_shot(image, top_k)?;
        let tags_pt = scores.iter().map(|tag| tag.tag_pt.clone()).collect();
        let tags_en = scores.iter().map(|tag| tag.tag_en.clone()).collect();
        let is_adult = scores.iter().any(|tag| tag.is_adult);
        Ok((tags_pt, tags_en, is_adult))
    }

    /// Scores **any** tag against `image` with the calibrated SigLIP 2 scorer (F3.3).
    ///
    /// There is no fixed vocabulary: each requested term is embedded as a text prompt and scored
    /// with `sigmoid(logit_scale * cosine + logit_bias)`. Terms the PT-BR dictionary knows are
    /// resolved to their canonical PT-BR/EN pair (and adult flag); unknown terms are preserved
    /// verbatim in `tag_pt` with an empty `tag_en`.
    ///
    /// One entry is returned per distinct normalized tag (see [`normalize_tag_key`]), ordered by
    /// descending score. No threshold is applied here so callers (custom tags in F3.4) can rank or
    /// cut with their own calibration; [`Self::tag_image_hybrid`] applies the per-tag threshold.
    pub fn score_tags(&self, image: &RgbaImage, tags: &[&str]) -> Result<Vec<TagScore>, UvError> {
        validate_rgba_image(image)?;
        let calibration = self.calibration();
        let img_emb = self.embedder.embed_image_768(image)?;

        let mut seen: HashSet<String> = HashSet::with_capacity(tags.len());
        let mut scored: Vec<TagScore> = Vec::with_capacity(tags.len());
        for raw in tags {
            let Some(resolved) = resolve_tag(raw) else {
                continue;
            };
            if !seen.insert(resolved.key.clone()) {
                continue;
            }
            let txt_emb = self.embedder.embed_text_768(&resolved.prompt)?;
            let cosine = uv_core::cosine_similarity_f32(&img_emb, &txt_emb).unwrap_or(0.0);
            scored.push(TagScore {
                tag_pt: resolved.tag_pt,
                tag_en: resolved.tag_en,
                score: siglip_score(cosine, calibration.logit_scale, calibration.logit_bias),
                is_adult: resolved.is_adult,
                evidence: TagEvidence::Siglip,
            });
        }

        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.tag_pt.cmp(&b.tag_pt))
        });
        Ok(scored)
    }

    /// Hybrid open-vocabulary tagger: real caption tags (maximum weight) fused with calibrated
    /// SigLIP 2 scores over the caption tags, the user's tags and optional vocabulary seeds.
    ///
    /// `free_tags` are the tags the real VLM caption (and/or the user) actually produced. They are
    /// kept even when SigLIP disagrees (`evidence = vlm`) because they are textual evidence from
    /// the image, not a zero-shot guess. Every candidate is also scored with SigLIP:
    ///
    /// - candidate only in the caption -> `score = VLM_FREE_TAG_WEIGHT`, `evidence = vlm`;
    /// - candidate only from SigLIP -> calibrated score, `evidence = siglip`, and it must reach
    ///   [`Self::threshold_for_tag`];
    /// - both agree -> `score = VLM_FREE_TAG_WEIGHT`, `evidence = vlm+siglip`.
    ///
    /// Candidates are deduplicated by [`normalize_tag_key`], keeping the original PT-BR display
    /// term and the EN term when the dictionary knows it. Nothing is censored: adult terms are
    /// scored and returned like any other term. The result is capped at [`Self::with_hybrid_top_k`].
    pub fn tag_image_hybrid(
        &self,
        image: &RgbaImage,
        free_tags: &[String],
    ) -> Result<Vec<TagScore>, UvError> {
        validate_rgba_image(image)?;
        let calibration = self.calibration();
        let img_emb = self.embedder.embed_image_768(image)?;

        // 1. Candidate set: real-caption/user tags first (maximum weight), then optional seeds.
        let mut candidates: Vec<HybridCandidate> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for raw in free_tags {
            if let Some(resolved) = resolve_tag(raw) {
                push_hybrid_candidate(&mut candidates, &mut index, resolved, true);
            }
        }
        if self.vocabulary_seeds {
            for concept in UNCENSORED_VOCABULARY {
                let resolved = ResolvedTag {
                    key: normalize_tag_key(concept.tag_pt),
                    tag_pt: concept.tag_pt.to_owned(),
                    tag_en: concept.tag_en.to_owned(),
                    is_adult: concept.is_adult,
                    prompt: concept.prompt.to_owned(),
                };
                push_hybrid_candidate(&mut candidates, &mut index, resolved, false);
            }
        }

        // 2. Reuse the cached seed embeddings instead of re-embedding the vocabulary prompts.
        let vocab_embeddings = self.get_or_init_vocab_embeddings()?;
        let mut seed_embeddings: HashMap<String, &Vec<f32>> =
            HashMap::with_capacity(UNCENSORED_VOCABULARY.len());
        for (concept, emb) in UNCENSORED_VOCABULARY.iter().zip(vocab_embeddings.iter()) {
            seed_embeddings
                .entry(normalize_tag_key(concept.tag_pt))
                .or_insert(emb);
        }

        // 3. Score every candidate, fuse and keep the top-k.
        let mut fused: Vec<(f32, f32, TagScore)> = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let cosine = match seed_embeddings.get(candidate.key.as_str()) {
                Some(emb) => uv_core::cosine_similarity_f32(&img_emb, emb).unwrap_or(0.0),
                None => {
                    let txt_emb = self.embedder.embed_text_768(&candidate.prompt)?;
                    uv_core::cosine_similarity_f32(&img_emb, &txt_emb).unwrap_or(0.0)
                }
            };
            let siglip = siglip_score(cosine, calibration.logit_scale, calibration.logit_bias);
            let threshold = self
                .tag_thresholds
                .threshold_for(&candidate.tag_pt, calibration.threshold);
            let above_threshold = siglip >= threshold;
            if !candidate.from_vlm && !above_threshold {
                continue;
            }
            let (score, evidence) = match (candidate.from_vlm, above_threshold) {
                (true, true) => (VLM_FREE_TAG_WEIGHT, TagEvidence::VlmSiglip),
                (true, false) => (VLM_FREE_TAG_WEIGHT, TagEvidence::Vlm),
                (false, _) => (siglip, TagEvidence::Siglip),
            };
            fused.push((
                score,
                siglip,
                TagScore {
                    tag_pt: candidate.tag_pt,
                    tag_en: candidate.tag_en,
                    score,
                    is_adult: candidate.is_adult,
                    evidence,
                },
            ));
        }

        // Fused score desc, then calibrated evidence desc, then PT-BR term for stable ties.
        fused.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.tag_pt.cmp(&b.2.tag_pt))
        });
        fused.truncate(self.hybrid_top_k);

        Ok(fused.into_iter().map(|(_, _, tag)| tag).collect())
    }

    /// Generates rich, uncensored bilingual captions and tags for an image using CUDA ONNX.
    pub fn caption_image(&self, image: &RgbaImage) -> Result<VisualCaptionOutput, UvError> {
        validate_rgba_image(image)?;
        let calibration = self.calibration();
        let tag_scores = self.tag_image_zero_shot(image, 10)?;
        // Resolve provenance before Florence runs, because acquiring the VLM slot may evict the
        // vision session and clear the loaded dtype.
        let model_id = self.scorer_model_id(&calibration);

        let tags_pt: Vec<String> = tag_scores.iter().map(|tag| tag.tag_pt.clone()).collect();
        let tags_en: Vec<String> = tag_scores.iter().map(|tag| tag.tag_en.clone()).collect();
        let is_adult = tag_scores.iter().any(|tag| tag.is_adult);

        let florence_caption = self.try_florence_caption(image).unwrap_or_default();

        let (caption_pt, caption_en) = if !florence_caption.is_empty() {
            let en = florence_caption.trim().to_owned();
            let pt = translate_florence_to_pt(&en, &tags_pt);
            (pt, en)
        } else {
            synthesize_bilingual_caption(&tags_pt, &tags_en, is_adult)
        };

        let evidence: Vec<f32> = tag_scores.iter().map(|tag| tag.score).collect();
        let confidence = caption_confidence(&evidence, calibration.threshold);

        Ok(VisualCaptionOutput {
            caption_pt,
            caption_en,
            tags_pt: tags_pt.clone(),
            tags_en,
            confidence,
            is_adult_context: is_adult,
            detected_elements: tags_pt,
            model_id,
            tag_scores,
        })
    }

    /// Inspects Florence-2 vision encoder if loaded, logging real GPU execution features.
    /// Does not produce mock/placeholder text sentences.
    fn try_florence_caption(&self, image: &RgbaImage) -> Option<String> {
        let _guard = self.manager.acquire(ModelRole::Vlm).ok()?;
        let sessions = self.manager.sessions_for(ModelRole::Vlm);
        if sessions.is_empty() {
            return None;
        }

        let vis_sess = sessions.iter().find(|s| {
            s.model_path()
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.contains("vision_encoder"))
        })?;

        let (tensor_nchw, rw, rh) = preprocess_florence_image(image, 384);
        let (feat_shape, feats) = vis_sess
            .run_f32_output(&[1, 3, rh, rw], &tensor_nchw, 0)
            .ok()?;

        if feat_shape.len() < 3 || feats.is_empty() {
            return None;
        }

        debug!(
            feats_len = feats.len(),
            feat_shape = ?feat_shape,
            "Florence-2 vision encoder completed on GPU"
        );

        // Zero mocks: no static placeholder sentence returned.
        None
    }
}

/// Tag resolved against the PT-BR dictionary (or preserved verbatim when unknown).
struct ResolvedTag {
    key: String,
    tag_pt: String,
    tag_en: String,
    is_adult: bool,
    prompt: String,
}

/// Candidate of [`UncensoredCaptioner::tag_image_hybrid`].
#[derive(Debug)]
struct HybridCandidate {
    key: String,
    tag_pt: String,
    tag_en: String,
    is_adult: bool,
    prompt: String,
    from_vlm: bool,
}

/// Resolves `raw` to its canonical PT-BR/EN pair, adult flag and zero-shot prompt.
fn resolve_tag(raw: &str) -> Option<ResolvedTag> {
    let display = display_tag(raw);
    let key = normalize_tag_key(raw);
    if key.is_empty() {
        return None;
    }
    if let Some(concept) = UNCENSORED_VOCABULARY.iter().find(|concept| {
        normalize_tag_key(concept.tag_pt) == key || normalize_tag_key(concept.tag_en) == key
    }) {
        return Some(ResolvedTag {
            // Canonical key: the dictionary PT-BR term, so "beach" and "praia" deduplicate.
            key: normalize_tag_key(concept.tag_pt),
            tag_pt: concept.tag_pt.to_owned(),
            tag_en: concept.tag_en.to_owned(),
            is_adult: concept.is_adult,
            prompt: concept.prompt.to_owned(),
        });
    }
    Some(ResolvedTag {
        key,
        tag_pt: display.clone(),
        tag_en: String::new(),
        is_adult: false,
        prompt: display,
    })
}

/// Merges `resolved` into `candidates`, deduplicating by [`normalize_tag_key`].
fn push_hybrid_candidate(
    candidates: &mut Vec<HybridCandidate>,
    index: &mut HashMap<String, usize>,
    resolved: ResolvedTag,
    from_vlm: bool,
) {
    if let Some(&position) = index.get(&resolved.key) {
        let existing = &mut candidates[position];
        existing.from_vlm |= from_vlm;
        existing.is_adult |= resolved.is_adult;
        if existing.tag_en.is_empty() {
            existing.tag_en = resolved.tag_en;
        }
        if existing.prompt.is_empty() {
            existing.prompt = resolved.prompt;
        }
        return;
    }
    index.insert(resolved.key.clone(), candidates.len());
    candidates.push(HybridCandidate {
        key: resolved.key,
        tag_pt: resolved.tag_pt,
        tag_en: resolved.tag_en,
        is_adult: resolved.is_adult,
        prompt: resolved.prompt,
        from_vlm,
    });
}

fn preprocess_florence_image(image: &RgbaImage, size: usize) -> (Vec<f32>, usize, usize) {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let w = image.width as usize;
    let h = image.height as usize;
    let rw = size;
    let rh = size;
    let plane = rw * rh;
    let mut out = vec![0.0_f32; 3 * plane];

    let scale_x = w as f32 / rw as f32;
    let scale_y = h as f32 / rh as f32;

    for dy in 0..rh {
        let sy =
            ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (h.saturating_sub(1)) as f32) as usize;
        for dx in 0..rw {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (w.saturating_sub(1)) as f32)
                as usize;
            let src = (sy * w + sx) * 4;
            let dst = dy * rw + dx;
            for c in 0..3 {
                let norm = (image.data[src + c] as f32) / 255.0;
                out[c * plane + dst] = (norm - MEAN[c]) / STD[c];
            }
        }
    }
    (out, rw, rh)
}

fn synthesize_bilingual_caption(
    tags_pt: &[String],
    tags_en: &[String],
    is_adult: bool,
) -> (String, String) {
    if tags_pt.is_empty() {
        return (
            "Imagem capturada com elementos visuais diversos.".to_owned(),
            "Image captured with diverse visual elements.".to_owned(),
        );
    }

    let joined_pt = tags_pt.join(", ");
    let joined_en = tags_en.join(", ");

    let caption_pt = if is_adult {
        format!("Fotografia intimista com elementos visuais de {joined_pt}.")
    } else {
        format!("Fotografia apresentando {joined_pt}.")
    };

    let caption_en = if is_adult {
        format!("Intimate photograph featuring {joined_en}.")
    } else {
        format!("Photograph featuring {joined_en}.")
    };

    (caption_pt, caption_en)
}

fn translate_florence_to_pt(en: &str, tags_pt: &[String]) -> String {
    if tags_pt.is_empty() {
        return format!("Cena detalhada: {en}");
    }
    let elements = tags_pt.join(", ");
    format!("Imagem com {elements}. {en}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_tag_key_folds_ptbr_accents_case_and_punctuation() {
        assert_eq!(normalize_tag_key("Pôr do sol"), "por do sol");
        assert_eq!(normalize_tag_key("  POR   DO SOL  "), "por do sol");
        assert_eq!(normalize_tag_key("pôr-do-sol"), "por do sol");
        assert_eq!(normalize_tag_key("PÔR DO SOL"), "por do sol");
        assert_eq!(normalize_tag_key("Surfando"), "surfando");
        assert_eq!(normalize_tag_key("gostosa"), "gostosa");
        assert_eq!(normalize_tag_key("beach"), "beach");
        assert_eq!(normalize_tag_key("  "), "");
    }

    #[test]
    fn display_tag_preserves_the_original_term() {
        assert_eq!(display_tag("  Pôr   do sol "), "Pôr do sol");
        assert_eq!(display_tag("Surfando"), "Surfando");
        assert_eq!(display_tag("gostosa"), "gostosa");
        assert_eq!(display_tag("Beach"), "Beach");
        assert_eq!(display_tag("   "), "");
    }

    #[test]
    fn normalize_and_display_disagree_only_on_presentation() {
        for term in ["Pôr do sol", "surfando", "gostosa", "beach", "Ação"] {
            assert_eq!(
                normalize_tag_key(&display_tag(term)),
                normalize_tag_key(term),
                "display_tag must not change the dedup key of {term:?}"
            );
        }
    }

    #[test]
    fn resolve_tag_maps_dictionary_pairs_and_keeps_unknown_terms() {
        let sunset = resolve_tag("Pôr do Sol").expect("resolved");
        assert_eq!(sunset.key, "por do sol");
        assert_eq!(sunset.tag_pt, "pôr do sol");
        assert_eq!(sunset.tag_en, "sunset");
        assert!(!sunset.prompt.is_empty());

        // English input resolves to the same PT-BR dictionary entry.
        let beach = resolve_tag("beach").expect("resolved");
        assert_eq!(beach.key, "praia");
        assert_eq!(beach.tag_pt, "praia");
        assert_eq!(beach.tag_en, "beach");

        // Adult vocabulary is preserved, not filtered.
        let adult = resolve_tag("corpo nu").expect("resolved");
        assert!(adult.is_adult);

        // Out-of-vocabulary slang keeps the original term and has no invented English.
        let slang = resolve_tag("surfando").expect("resolved");
        assert_eq!(slang.key, "surfando");
        assert_eq!(slang.tag_pt, "surfando");
        assert!(slang.tag_en.is_empty());
        assert!(!slang.is_adult);
        assert_eq!(slang.prompt, "surfando");

        // A term outside the dictionary is still scored (open vocabulary), not dropped.
        let slang = resolve_tag("Gostosa").expect("resolved");
        assert_eq!(slang.key, "gostosa");
        assert_eq!(slang.tag_pt, "Gostosa", "original spelling is preserved");
        assert!(
            !slang.is_adult,
            "no adult flag is invented for unknown terms"
        );

        assert!(resolve_tag("   ").is_none());
    }

    #[test]
    fn hybrid_candidates_dedup_by_folded_key_and_merge_evidence() {
        let mut candidates = Vec::new();
        let mut index = HashMap::new();

        let mut add = |raw: &str, from_vlm: bool| {
            if let Some(resolved) = resolve_tag(raw) {
                push_hybrid_candidate(&mut candidates, &mut index, resolved, from_vlm);
            }
        };

        add("Pôr do Sol", true);
        add("por do sol", false);
        add("sunset", true);
        add("Surfando", true);
        add("surfando", false);

        assert_eq!(
            candidates.len(),
            2,
            "duplicates must collapse: {candidates:?}"
        );
        let sunset = candidates
            .iter()
            .find(|candidate| candidate.key == "por do sol")
            .expect("sunset candidate");
        assert_eq!(sunset.tag_pt, "pôr do sol");
        assert_eq!(sunset.tag_en, "sunset");
        assert!(sunset.from_vlm, "the caption evidence must be kept");

        let surf = candidates
            .iter()
            .find(|candidate| candidate.key == "surfando")
            .expect("out-of-vocabulary candidate");
        assert_eq!(surf.tag_pt, "Surfando", "the original term is preserved");
        assert!(surf.tag_en.is_empty());
        assert!(surf.from_vlm);
    }

    #[test]
    fn tag_threshold_overrides_only_apply_to_calibrated_tags() {
        let mut overrides = TagThresholdOverrides::new();
        assert!(overrides.is_empty());
        assert_eq!(overrides.threshold_for("Pôr do sol", 0.5), 0.5);

        assert!(overrides.insert("Pôr do Sol", 0.62));
        assert_eq!(overrides.len(), 1);
        assert_eq!(overrides.threshold_for("por-do-sol", 0.5), 0.62);
        assert_eq!(overrides.threshold_for("praia", 0.5), 0.5);

        // Broken calibration never lands: out-of-range and non-finite values are refused.
        assert!(!overrides.insert("praia", 0.0));
        assert!(!overrides.insert("praia", 1.0));
        assert!(!overrides.insert("praia", f32::NAN));
        assert!(!overrides.insert("praia", -0.3));
        assert_eq!(overrides.len(), 1);

        let overrides = TagThresholdOverrides::new().with("surfando", 0.7);
        assert_eq!(overrides.threshold_for("surfando", 0.5), 0.7);
    }

    #[test]
    fn tag_evidence_tokens_are_stable() {
        assert_eq!(TagEvidence::default(), TagEvidence::Siglip);
        assert_eq!(TagEvidence::Vlm.as_str(), "vlm");
        assert_eq!(TagEvidence::Siglip.as_str(), "siglip");
        assert_eq!(TagEvidence::VlmSiglip.as_str(), "vlm+siglip");
    }
}
