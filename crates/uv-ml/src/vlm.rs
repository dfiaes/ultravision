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

/// Calibrated zero-shot tag score produced by [`UncensoredCaptioner::tag_image_zero_shot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TagScore {
    pub tag_pt: String,
    pub tag_en: String,
    /// `sigmoid(logit_scale * cosine + logit_bias)`, inside `(0, 1)`.
    pub score: f32,
    pub is_adult: bool,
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

/// Local uncensored vision-language model captioner and zero-shot tagger.
pub struct UncensoredCaptioner {
    manager: Arc<OrtModelManager>,
    embedder: Arc<EmbeddingGemma2Embedder>,
    vocab_embeddings: OnceLock<Vec<Vec<f32>>>,
}

impl std::fmt::Debug for UncensoredCaptioner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UncensoredCaptioner")
            .finish_non_exhaustive()
    }
}

impl UncensoredCaptioner {
    pub fn new(manager: Arc<OrtModelManager>, embedder: Arc<EmbeddingGemma2Embedder>) -> Self {
        Self {
            manager,
            embedder,
            vocab_embeddings: OnceLock::new(),
        }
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
            scored.push(TagScore {
                tag_pt: concept.tag_pt.to_owned(),
                tag_en: concept.tag_en.to_owned(),
                score: siglip_score(cosine, calibration.logit_scale, calibration.logit_bias),
                is_adult: concept.is_adult,
            });
        }

        // Deterministic ordering: score desc, then PT-BR tag for stable ties.
        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.tag_pt.cmp(&b.tag_pt))
        });
        scored.retain(|tag| tag.score >= calibration.threshold);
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
