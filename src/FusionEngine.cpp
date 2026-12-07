#include "FusionEngine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

double FusionEngine::computeCompressionGamma(int estimated_jpeg_quality, bool is_valid_jpeg) {
    if (!is_valid_jpeg || estimated_jpeg_quality <= 0) {
        return 1.0;
    }

    constexpr double gamma_min = 0.15;
    constexpr double q0 = 62.0;
    constexpr double k = 0.18;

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

        out_base_weight = 1.15;
        double claimed_prob = 0.0;

        switch (bundle.declared_source) {
            case DeclaredSource::CAMERA:  claimed_prob = src.prob_camera;  break;
            case DeclaredSource::SCANNER: claimed_prob = src.prob_scanner; break;
            case DeclaredSource::PRINT:   claimed_prob = src.prob_print;   break;
            default: break;
        }

        if (claimed_prob < 0.35) {
            notes.push_back(
                "Rebaixamento por inconsistência de origem: probabilidade física da fonte declarada = " +
                std::to_string(static_cast<int>(claimed_prob * 100.0)) + "%."
            );
            return std::clamp(0.5 * claimed_prob, 0.02, 0.35);
        }
        return std::clamp(claimed_prob, 0.35, 0.98);
    }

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
    if (fft_peak_zscore <= 4.5) {
        return 1.0;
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
    return std::clamp(1.0 - 0.95 * t, 0.05, 1.0);
}

double FusionEngine::computeVetoMultiplier(const ForensicEvidenceBundle& bundle,
                                           std::vector<std::string>& veto_notes) {
    double veto = 1.0;

    const bool is_print_context = (bundle.declared_source == DeclaredSource::PRINT ||
                                   bundle.source.inferred_source == DeclaredSource::PRINT);

    // 1. Assinatura explícita de gerador de IA nos metadados XMP/EXIF/IPTC
    if (bundle.metadata.has_ai_source_tag) {
        veto *= 0.15;
        veto_notes.push_back("VETO CRÍTICO: Metadados contêm assinatura explícita de geração/edição por IA.");
    }

    // 2. Contradição direta no modo DECLARED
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

    // 4. Síntese global por IA detectada pela correlação cromática YCbCr
    const double global_ycbcr_veto_thresh = is_print_context ? 0.48 : 0.35;
    if (bundle.spatial.ycbcr.max_luma_chroma_corr > global_ycbcr_veto_thresh) {
        veto *= 0.35;
        veto_notes.push_back("VETO CROMÁTICO: Forte acoplamento de ruído YCbCr característico de decodificador neural.");
    }

    // 5. Falha global de correlação física PRNU quando uma referência foi fornecida
    // (Em Print de tela, o redimensionamento do monitor rompe o alinhamento 1:1 do sensor)
    if (bundle.has_prnu_reference && !bundle.prnu_pce.same_sensor_match &&
        !bundle.metadata.high_compression_detected && !is_print_context) {
        veto *= 0.25;
        veto_notes.push_back("VETO DE SENSOR (PRNU): Ruído residual incompatível com o sensor físico de referência.");
    }

    // 6. Adulteração espacial localizada (Splicing / Inpainting de objeto inserido)
    bool spatial_converged = false;
    for (const auto& f : bundle.spatial.findings) {
        if (f.find("CONVERGÊNCIA ESPACIAL") != std::string::npos) {
            spatial_converged = true;
            break;
        }
    }

    const bool ela_local = bundle.spatial.ela.local_manipulation_detected;
    const bool dct_local = (bundle.dct.success && bundle.dct.local_tampering_ratio > 0.015);
    const bool dct_clean_jpeg = (bundle.metadata.is_valid_jpeg && bundle.dct.success &&
                                 bundle.dct.local_tampering_ratio == 0.0);

    if (spatial_converged) {
        veto *= is_print_context ? 0.45 : 0.22;
        veto_notes.push_back(
            "VETO DE ADULTERAÇÃO LOCAL (ELA + YCbCr): Convergência co-localizada de anomalia de "
            "recompressão e quebra de ruído cromático confirma inserção/edição parcial."
        );
    } else if (ela_local && dct_local) {
        veto *= 0.25;
        veto_notes.push_back(
            "VETO DE ADULTERAÇÃO LOCAL (ELA + DCT): Quebra localizada de quantização DCT e "
            "erro de recompressão confirmam inserção/edição parcial."
        );
    } else if (ela_local && !dct_clean_jpeg && !is_print_context &&
               bundle.spatial.ela.local_anomaly_ratio > 0.0030) {
        veto *= 0.38;
        veto_notes.push_back(
            "PENALIDADE DE ADULTERAÇÃO LOCAL (ELA): Região contígua com resposta anômala à recompressão."
        );
    }

    // 7. Apagamento localizado da assinatura PRNU dentro de uma foto da câmera calibrada
    if (bundle.has_prnu_reference && bundle.prnu_pce.same_sensor_match &&
        bundle.prnu_pce.diagnostic.find("perda localizada") != std::string::npos) {
        veto *= 0.45;
        veto_notes.push_back(
            "PENALIDADE DE PRNU LOCAL: Supressão localizada do ruído do sensor em sub-região da imagem."
        );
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

    const bool is_print_context = (bundle.declared_source == DeclaredSource::PRINT ||
                                   bundle.source.inferred_source == DeclaredSource::PRINT);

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

    registerModule("Auditoria de Metadados & DQT",
                   bundle.metadata.integrity_score,
                   bundle.metadata.confidence_weight,
                   0.20,
                   true);

    registerModule("Análise de Coeficientes DCT (Dupla Compressão/Splicing)",
                   bundle.dct.integrity_score,
                   bundle.dct.confidence_weight,
                   0.25,
                   bundle.dct.success);

    registerModule("Análise Espacial (ELA) & Coerência YCbCr",
                   bundle.spatial.integrity_score,
                   bundle.spatial.confidence_weight,
                   0.65,
                   true);

    double src_base_weight = 0.85;
    double src_score = computeSourceScore(bundle, src_base_weight, verdict.consolidated_findings);
    registerModule("Classificação Física de Origem (CFA / Ruído)",
                   src_score,
                   src_base_weight,
                   1.00,
                   true);

    double total_pixels = std::max(
        1024.0,
        static_cast<double>(bundle.metadata.image_width) * bundle.metadata.image_height
    );
    double adaptive_z_thresh = std::sqrt(2.0 * std::log(total_pixels / 2.0)) + 0.55;

    double fft_score = 1.0;
    if (bundle.fft_peak_zscore > adaptive_z_thresh) {
        fft_score = std::clamp(1.0 - (bundle.fft_peak_zscore - adaptive_z_thresh) / 6.0, 0.05, 1.0);
        verdict.consolidated_findings.push_back(
            "Anomalia espectral no domínio FFT 2D (Z-Score = " +
            std::to_string(bundle.fft_peak_zscore) +
            " > limiar adaptativo " + std::to_string(adaptive_z_thresh) + ")."
        );
    }
    registerModule("Análise Espectral FFT 2D (Artefatos de IA)",
                   fft_score,
                   0.85,
                   0.95,
                   true);

    if (bundle.has_prnu_reference) {
        double prnu_score = 0.5;
        double prnu_weight = 1.25;

        if (bundle.prnu_pce.same_sensor_match) {
            prnu_score = std::clamp(0.75 + 0.25 * std::min(1.0, bundle.prnu_pce.pce_value / 120.0), 0.75, 1.0);
        } else if (is_print_context) {
            // Captura de tela (Print) reescala e recorta a imagem exibida, impedindo alinhamento 1:1 com o sensor
            prnu_score = 0.75;
            prnu_weight = 0.35;
            verdict.consolidated_findings.push_back(
                "NOTA DE SENSOR (PRNU): Comparação direta atenuada porque capturas de tela (Print) "
                "reescalam e recortam a grade espacial do sensor."
            );
        } else {
            prnu_score = std::clamp(bundle.prnu_pce.pce_value / 60.0 * 0.40, 0.02, 0.40);
        }

        registerModule("Impressão Digital do Sensor (PRNU / PCE)",
                       prnu_score,
                       prnu_weight,
                       1.00,
                       true);
    }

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

    verdict.veto_multiplier = computeVetoMultiplier(bundle, verdict.consolidated_findings);

    constexpr double degraded_anchor = 0.35;
    double compression_adjusted = verdict.epistemic_certainty_kappa * verdict.base_weighted_score +
                                  (1.0 - verdict.epistemic_certainty_kappa) * degraded_anchor;

    double final_prob = std::clamp(verdict.veto_multiplier * compression_adjusted, 0.0, 1.0);
    verdict.reliability_percentage = final_prob * 100.0;
    verdict.category = classifyPercentage(verdict.reliability_percentage, verdict.category_label);

    if (verdict.category == ReliabilityVerdict::INCONCLUSIVE_DEGRADED && verdict.veto_multiplier < 0.85) {
        verdict.category_label = "SUSPEITA DE MANIPULAÇÃO / INCONSISTÊNCIA PERICIAL (Indícios relevantes de edição)";
    }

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