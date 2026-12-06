#include "FusionEngine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

double FusionEngine::computeCompressionGamma(int estimated_jpeg_quality, bool is_valid_jpeg) {
    // Imagens sem perda (ex.: PNG nativo) ou sem qualidade estimada mantêm fator unitário
    if (!is_valid_jpeg || estimated_jpeg_quality <= 0) {
        return 1.0;
    }

    constexpr double gamma_min = 0.15;
    constexpr double q0 = 62.0;   // Ponto de inflexão de degradação física
    constexpr double k = 0.18;    // Inclinação da curva sigmoide

    double q = static_cast<double>(estimated_jpeg_quality);
    double sigmoid = 1.0 / (1.0 + std::exp(-k * (q - q0)));
    return gamma_min + (1.0 - gamma_min) * sigmoid;
}

double FusionEngine::computeSourceScore(const ForensicEvidenceBundle& bundle,
                                        double& out_base_weight,
                                        std::vector<std::string>& notes) {
    const auto& src = bundle.source;

    if (bundle.mode == AnalysisMode::DECLARED &&
        bundle.declared_source != DeclaredSource::UNKNOWN) {

        out_base_weight = 1.15; // Peso elevado quando o perito testa uma alegação formal
        double claimed_prob = 0.0;

        switch (bundle.declared_source) {
            case DeclaredSource::CAMERA:  claimed_prob = src.prob_camera;  break;
            case DeclaredSource::SCANNER: claimed_prob = src.prob_scanner; break;
            case DeclaredSource::PRINT:   claimed_prob = src.prob_print;   break;
            default: break;
        }

        // Penalidade não linear caso a fonte declarada seja rejeitada pelos sinais físicos
        if (claimed_prob < 0.35) {
            notes.push_back(
                "Rebaixamento por inconsistência de origem: probabilidade física da fonte declarada = " +
                std::to_string(static_cast<int>(claimed_prob * 100.0)) + "%."
            );
            return std::clamp(0.5 * claimed_prob, 0.02, 0.35);
        }
        return std::clamp(claimed_prob, 0.35, 0.98);
    }

    // MODO BLIND (Cego): avalia a nitidez da assinatura física via Entropia de Shannon
    out_base_weight = 0.80;
    constexpr double eps = 1e-12;
    const double probs[3] = {src.prob_camera, src.prob_scanner, src.prob_print};

    double entropy = 0.0;
    double max_p = 0.0;
    for (double p : probs) {
        max_p = std::max(max_p, p);
        if (p > eps) {
            entropy -= p * std::log(p);
        }
    }
    double norm_entropy = std::clamp(entropy / std::log(3.0), 0.0, 1.0);
    double certainty = 1.0 - norm_entropy;

    return std::clamp(0.50 + 0.45 * certainty * max_p, 0.50, 0.95);
}

double FusionEngine::computeAiSpectralScore(double fft_peak_zscore, std::vector<std::string>& notes) {
    // Em fotografias naturais, picos de alta frequência no espectro FFT residual têm Z < 4.5.
    // Redes generativas (VAE/GAN upsampling) produzem picos periódicos com Z > 5.5.
    if (fft_peak_zscore <= 4.5) {
        return 0.95;
    }
    if (fft_peak_zscore >= 8.5) {
        notes.push_back(
            "Picos espectrais periódicos severos no domínio FFT 2D (Z-Score = " +
            std::to_string(fft_peak_zscore) + "): forte assinatura de upsampling de IA generativa."
        );
        return 0.05;
    }

    double t = (fft_peak_zscore - 4.5) / 4.0;
    notes.push_back(
        "Anomalia espectral moderada no domínio FFT 2D (Z-Score = " +
        std::to_string(fft_peak_zscore) + ")."
    );
    return std::clamp(0.95 - 0.90 * t, 0.05, 0.95);
}

double FusionEngine::computeVetoMultiplier(const ForensicEvidenceBundle& bundle,
                                           std::vector<std::string>& veto_notes) {
    double veto = 1.0;

    // 1. Assinatura explícita de gerador de IA nos metadados XMP/EXIF/IPTC
    if (bundle.metadata.has_ai_source_tag) {
        veto *= 0.15;
        veto_notes.push_back("VETO CRÍTICO: Metadados contêm assinatura explícita de geração/edição por IA.");
    }

    // 2. Contradição direta no modo DECLARED (ex.: alegou Câmera, mas física indica Print com > 75%)
    if (bundle.mode == AnalysisMode::DECLARED &&
        bundle.declared_source != DeclaredSource::UNKNOWN &&
        bundle.declared_source != bundle.source.inferred_source) {

        double inferred_prob = std::max({bundle.source.prob_camera,
                                         bundle.source.prob_scanner,
                                         bundle.source.prob_print});
        if (inferred_prob > 0.72 && !bundle.metadata.high_compression_detected) {
            veto *= 0.30;
            veto_notes.push_back("VETO DE ORIGEM: Assinatura física contradiz diretamente a fonte declarada.");
        }
    }

    // 3. Contradição estrutural EXIF de câmera com tabela DQT padrão de software (libjpeg)
    if (bundle.metadata.dqt_exif_contradiction) {
        veto *= 0.55;
        veto_notes.push_back("PENALIDADE ESTRUTURAL: Cabeçalho EXIF de câmera incompatível com matriz DQT de software.");
    }

    // 4. Síntese global por IA detectada pela correlação cromática YCbCr (> 0.35)
    if (bundle.spatial.ycbcr.max_luma_chroma_corr > 0.35) {
        veto *= 0.35;
        veto_notes.push_back("VETO CROMÁTICO: Forte acoplamento de ruído YCbCr característico de decodificador neural.");
    }

    // 5. Falha de correlação física PRNU quando uma imagem/perfil da câmera suspeita foi fornecido
    if (bundle.has_prnu_reference && !bundle.prnu_pce.same_sensor_match &&
        !bundle.metadata.high_compression_detected) {
        veto *= 0.25;
        veto_notes.push_back("VETO DE SENSOR (PRNU): Ruído residual incompatível com o sensor físico de referência.");
    }

    return std::clamp(veto, 0.05, 1.0);
}

ReliabilityVerdict FusionEngine::classifyPercentage(double pct, std::string& out_label) {
    if (pct >= 85.0) {
        out_label = "ALTA CONFIABILIDADE (Evidências íntegras e consistentes)";
        return ReliabilityVerdict::HIGH_RELIABILITY;
    }
    if (pct >= 50.0) {
        out_label = "CONFIABILIDADE MODERADA / RESSALVAS (Ausência parcial de metadados ou compressão leve)";
        return ReliabilityVerdict::MODERATE_RELIABILITY;
    }
    if (pct >= 20.0) {
        out_label = "INCONCLUSIVO / ALTA DEGRADAÇÃO (Compressão severa suprimiu rastros físicos)";
        return ReliabilityVerdict::INCONCLUSIVE_DEGRADED;
    }
    out_label = "BAIXA CONFIABILIDADE / FORTES INDÍCIOS DE MANIPULAÇÃO OU SÍNTESE POR IA";
    return ReliabilityVerdict::LOW_RELIABILITY_FORGED;
}

FinalForensicVerdict FusionEngine::evaluate(const ForensicEvidenceBundle& bundle) {
    FinalForensicVerdict verdict;

    // 1. Calcula o fator de atenuação gamma(Q) por compressão JPEG
    const double gamma = computeCompressionGamma(bundle.metadata.estimated_jpeg_quality,
                                                 bundle.metadata.is_valid_jpeg);
    verdict.compression_attenuation_gamma = gamma;

    if (bundle.metadata.high_compression_detected) {
        verdict.consolidated_findings.push_back(
            "ATENUAÇÃO POR ALTA COMPRESSÃO: Qualidade JPEG estimada em " +
            std::to_string(bundle.metadata.estimated_jpeg_quality) +
            "%. Pesos dos testes físicos (CFA/PRNU/FFT) reduzidos para fator gamma = " +
            std::to_string(gamma) + "."
        );
    }

    auto registerModule = [&](const std::string& name,
                              double score,
                              double base_w,
                              double compression_sensitivity,
                              bool is_active) {
        if (!is_active || base_w <= 0.0) return;
        double eff_w = base_w * ((1.0 - compression_sensitivity) + compression_sensitivity * gamma);
        verdict.contributions.push_back({name, std::clamp(score, 0.0, 1.0), base_w, eff_w, true});
    };

    // 2. Registra cada camada com sua sensibilidade específica à compressão (beta_i)
    // Camada 1: Metadados e DQT (baixa sensibilidade à compressão: beta = 0.20)
    registerModule("Auditoria de Metadados & DQT",
                   bundle.metadata.integrity_score,
                   bundle.metadata.confidence_weight,
                   0.20,
                   true);

    // Camada 2: Coeficientes DCT (apenas para arquivos JPEG válidos: beta = 0.25)
    registerModule("Análise de Coeficientes DCT (Dupla Compressão/Splicing)",
                   bundle.dct.integrity_score,
                   bundle.dct.confidence_weight,
                   0.25,
                   bundle.dct.success);

    // Camada 3: Espacial (ELA + Correlação Cromática YCbCr: beta = 0.65)
    registerModule("Análise Espacial (ELA) & Coerência YCbCr",
                   bundle.spatial.integrity_score,
                   bundle.spatial.confidence_weight,
                   0.65,
                   true);

    // Camada 4: Origem Física (CFA Demosaicing + Ruído 1D/Print: beta = 1.00)
    double src_base_weight = 0.85;
    double src_score = computeSourceScore(bundle, src_base_weight, verdict.consolidated_findings);
    registerModule("Classificação Física de Origem (CFA / Ruído)",
                   src_score,
                   src_base_weight,
                   1.00,
                   true);

    // Camada 5: Espectro FFT 2D para detecção de IA (beta = 0.95)
    if (bundle.fft_peak_zscore > 0.0) {
        double fft_score = computeAiSpectralScore(bundle.fft_peak_zscore, verdict.consolidated_findings);
        registerModule("Análise Espectral FFT 2D (Artefatos de IA)",
                       fft_score,
                       0.85,
                       0.95,
                       true);
    }

    // Camada 6: Correlação PRNU contra sensor de referência (opcional: beta = 1.00)
    if (bundle.has_prnu_reference) {
        double prnu_score = bundle.prnu_pce.same_sensor_match
                                ? std::clamp(0.75 + 0.25 * std::min(1.0, bundle.prnu_pce.pce_value / 120.0), 0.75, 1.0)
                                : std::clamp(bundle.prnu_pce.pce_value / 60.0 * 0.40, 0.02, 0.40);
        registerModule("Impressão Digital do Sensor (PRNU / PCE)",
                       prnu_score,
                       1.25,
                       1.00,
                       true);
    }

    // 3. Soma ponderada e cálculo da certeza epistêmica kappa
    double sum_base_weights = 0.0;
    double sum_eff_weights = 0.0;
    double weighted_score_sum = 0.0;

    for (const auto& m : verdict.contributions) {
        sum_base_weights += m.base_weight;
        sum_eff_weights += m.effective_weight;
        weighted_score_sum += m.effective_weight * m.raw_score;
    }

    verdict.base_weighted_score = (sum_eff_weights > 1e-9)
                                      ? (weighted_score_sum / sum_eff_weights)
                                      : 0.5;

    verdict.epistemic_certainty_kappa = (sum_base_weights > 1e-9)
                                            ? std::clamp(sum_eff_weights / sum_base_weights, 0.0, 1.0)
                                            : 1.0;

    // 4. Calcula multiplicador de veto crítico e ancora degradação por compressão
    verdict.veto_multiplier = computeVetoMultiplier(bundle, verdict.consolidated_findings);

    constexpr double degraded_anchor = 0.35; // 35% (centro da faixa Inconclusivo / Degradada)
    double compression_adjusted = verdict.epistemic_certainty_kappa * verdict.base_weighted_score +
                                  (1.0 - verdict.epistemic_certainty_kappa) * degraded_anchor;

    double final_prob = std::clamp(verdict.veto_multiplier * compression_adjusted, 0.0, 1.0);
    verdict.reliability_percentage = final_prob * 100.0;
    verdict.category = classifyPercentage(verdict.reliability_percentage, verdict.category_label);

    // 5. Agrega os achados textuais detalhados de todos os módulos
    auto appendAll = [&](const std::vector<std::string>& src_list) {
        verdict.consolidated_findings.insert(verdict.consolidated_findings.end(),
                                             src_list.begin(), src_list.end());
    };
    appendAll(bundle.metadata.findings);
    appendAll(bundle.dct.findings);
    appendAll(bundle.spatial.findings);
    appendAll(bundle.source.findings);

    return verdict;
}