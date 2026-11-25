# UV2-107 — Ablações por estágio

- Run: `uv2-107-dev-1795575507286` · split `dev` · perfil `full` · conjunto `1368a3f47d285f34f44b264edaa9c540a64f2616f419d01825a0260003f9f875`
- Índice: geração 1 · 880 vetores · fingerprint `1c1b163abc1166281e5cfdf3896d420a553e5b56176a3f692919bf732c70e3fb` · inalterado=true
- Git: `9ea914204717856db48a321f0c056c992b2c506d` · dirty=Some(false) · classes anotadas=false
- Paridade `default_deep` × baseline: top-10 41/41 · exata=true

| Variante | Modo | R@10 | nDCG@10 | MRR@10 | Success@10 | judged@10 | cand@100 | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lexical_fast` | Fast | 0.4014 | 0.5017 | 0.6621 | 0.9750 | 0.4906 | 0.8155 | 7.91 | 18.02 |
| `visual_fast` | Fast | 0.0940 | 0.1181 | 0.2434 | 0.6750 | 0.1275 | 0.8024 | 95.37 | 116.47 |
| `hybrid_exact_fast` | Fast | 0.3649 | 0.4515 | 0.5996 | 0.9500 | 0.4375 | 0.9007 | 115.89 | 134.33 |
| `default_fast` | Fast | 0.3760 | 0.4611 | 0.5831 | 0.9750 | 0.4550 | 0.8796 | 138.95 | 165.49 |
| `default_no_personalization_fast` | Fast | 0.1530 | 0.1798 | 0.3093 | 0.8750 | 0.1950 | 0.8527 | 141.66 | 175.69 |
| `default_no_aggregation_fast` | Fast | 0.3760 | 0.4611 | 0.5831 | 0.9750 | 0.4550 | 0.9275 | 139.02 | 156.10 |
| `hybrid_exact_deep` | Deep | 0.3840 | 0.5081 | 0.7154 | 0.9750 | 0.4725 | 0.9024 | 4787.44 | 9131.94 |
| `default_deep` | Deep | 0.4143 | 0.5301 | 0.7042 | 1.0000 | 0.5075 | 0.8719 | 9170.23 | 9779.03 |

## Classe `unclassified`

| Variante | Consultas | Positivas | R@10 | nDCG@10 | MRR@10 | judged@10 | cand@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lexical_fast` | 41 | 40 | 0.4014 | 0.5017 | 0.6621 | 0.4906 | 0.8155 |
| `visual_fast` | 41 | 40 | 0.0940 | 0.1181 | 0.2434 | 0.1275 | 0.8024 |
| `hybrid_exact_fast` | 41 | 40 | 0.3649 | 0.4515 | 0.5996 | 0.4375 | 0.9007 |
| `default_fast` | 41 | 40 | 0.3760 | 0.4611 | 0.5831 | 0.4550 | 0.8796 |
| `default_no_personalization_fast` | 41 | 40 | 0.1530 | 0.1798 | 0.3093 | 0.1950 | 0.8527 |
| `default_no_aggregation_fast` | 41 | 40 | 0.3760 | 0.4611 | 0.5831 | 0.4550 | 0.9275 |
| `hybrid_exact_deep` | 41 | 40 | 0.3840 | 0.5081 | 0.7154 | 0.4725 | 0.9024 |
| `default_deep` | 41 | 40 | 0.4143 | 0.5301 | 0.7042 | 0.5075 | 0.8719 |

## Limitações
- as consultas não têm classe anotada; by_class contém apenas unclassified e o critério de tabela por classe segue pendente
