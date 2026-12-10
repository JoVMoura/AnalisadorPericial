#ifndef FUSION_ENGINE_HPP
#define FUSION_ENGINE_HPP

#include "MetadataAuditor.hpp"
#include "DctForensics.hpp"
#include "SpatialForensics.hpp"
#include "SourceClassifier.hpp"
#include "PrnuExtractor.hpp"

#include <string>
#include <vector>

enum class AnalysisMode {
    DECLARED, // Usuário fornece a fonte alegada (CAMERA, SCANNER, PRINT)
    BLIND     // Avaliação automática sem declaração prévia de origem
};

enum class ReliabilityVerdict {
    HIGH_RELIABILITY,      // 85% - 100%: Alta Confiabilidade
    MODERATE_RELIABILITY,  // 50% - 84%:  Confiabilidade Moderada / Ressalvas
    INCONCLUSIVE_DEGRADED, // 20% - 49%:  Inconclusivo / Alta Degradação (Compressão)
    LOW_RELIABILITY_FORGED // 0%  - 19%:  Baixa Confiabilidade / Fortes Indícios de Manipulação
};

struct ModuleContribution {
    std::string module_name;
    double raw_score = 0.0;        // S_i in [0, 1]
    double base_weight = 0.0;      // W_{i,0}
    double effective_weight = 0.0; // W_i^{eff} após atenuação por compressão
    bool active = false;
};

struct ForensicEvidenceBundle {
    AnalysisMode mode = AnalysisMode::BLIND;
    DeclaredSource declared_source = DeclaredSource::UNKNOWN;

    MetadataAuditResult metadata;
    DctForensicResult dct;
    SpatialForensicReport spatial;
    SourceClassificationResult source;

    // Métricas opcionais / complementares
    double fft_peak_zscore = 0.0;  // Do SignalForensics (espectro 2D de ruído residual)
    bool has_prnu_reference = false;
    PceResult prnu_pce;
};

struct FinalForensicVerdict {
    double reliability_percentage = 0.0; // 0.0 a 100.0
    ReliabilityVerdict category = ReliabilityVerdict::INCONCLUSIVE_DEGRADED;
    std::string category_label;

    // Transparência matemática para o laudo pericial
    double compression_attenuation_gamma = 1.0; // Fator gamma(Q)
    double epistemic_certainty_kappa = 1.0;     // Fração de evidência preservada
    double veto_multiplier = 1.0;               // Penalidade por contradição crítica
    double base_weighted_score = 0.0;

    std::vector<ModuleContribution> contributions;
    std::vector<std::string> consolidated_findings;
};

class FusionEngine {
public:
    static FinalForensicVerdict evaluate(const ForensicEvidenceBundle& bundle);

private:
    static double computeCompressionGamma(int estimated_jpeg_quality, bool is_valid_jpeg);
    static double computeSourceScore(const ForensicEvidenceBundle& bundle,
                                     double& out_base_weight,
                                     std::vector<std::string>& notes);
    static double computeAiSpectralScore(double fft_peak_zscore,
                                         int image_width,
                                         int image_height,
                                         std::vector<std::string>& notes);
    static double computeVetoMultiplier(const ForensicEvidenceBundle& bundle,
                                        std::vector<std::string>& veto_notes);
    static ReliabilityVerdict classifyPercentage(double pct, std::string& out_label);
};

#endif // FUSION_ENGINE_HPP