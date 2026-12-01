# 02_Detektionsleistung.R
# Masterarbeit Koeck: Precision, Recall, F1, Miss Rate je Versuch (Detektionstabellen)
# Original: 0_RScripts/08_Detektion.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

# ============================================================
# 08_Detektion.R
# Detektionsebene (Ebene 1): Precision / Recall / F1 aus TP/FP/FN
#
# Aggregation ueber die 5 Versuche:
#   MAKRO (primaer): je Versuch rechnen, dann UNGEWICHTET mitteln (+/- SD).
#     -> behandelt jeden Standort gleich, deckt die Standort-Streuung auf
#        (die bei CV die eigentliche Aussage ist).
#   MIKRO (sekundaer): alle TP/FP/FN poolen, dann Metriken.
#     -> "Gesamtbild", grosse Versuche dominieren, schwache Standorte verdeckt.
#
# P = TP/(TP+FP) | R = TP/(TP+FN) | F1 = 2TP/(2TP+FP+FN) | Miss = FN/(TP+FN) = 1-R
# F1 ist das harmonische Mittel aus P und R.
#
# Ablation ist bereits in den Daten: Suffix "2m" = GSD-Simulation (2 m Hoehe),
# "NC" = nicht farbkorrigiert. Standard = farbkorrigiert, volle Aufloesung.
# ============================================================

library(readr); library(dplyr); library(tidyr)
library(ggplot2); library(stringr)

pfad_det <- "data/results/DatenDetection.csv"
out_tab  <- "output/tables/"
out_plot <- "output/figures/"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

# --- Laden & Metriken neu aus TP/FP/FN rechnen (volle Praezision) ------------
det <- read_csv2(pfad_det) %>%
  mutate(across(c(TP, FP, FN), as.integer)) %>%
  mutate(
    Basis = str_remove(Methode, "2m$|NC$"),                 # CV oder OD
    Bedingung = case_when(
      str_detect(Methode, "2m$") ~ "GSD_2m",
      str_detect(Methode, "NC$") ~ "nichtCC",
      TRUE                        ~ "Standard"
    ),
    Precision = TP / (TP + FP),
    Recall    = TP / (TP + FN),
    F1        = 2 * TP / (2 * TP + FP + FN),
    Miss      = FN / (TP + FN)                               # = 1 - Recall
  ) %>%
  select(Versuch, Flaeche, Basis, Bedingung, TP, FP, FN,
         Precision, Recall, F1, Miss)

write_csv2(det, paste0(out_tab, "02_Detektion_je_Versuch.csv"))

# --- MAKRO: Mittel +/- SD ueber die Versuche --------------------------------
makro <- det %>%
  group_by(Basis, Bedingung, Flaeche) %>%
  summarise(
    n        = n(),
    F1_mean  = mean(F1),  F1_sd = sd(F1), F1_min = min(F1), F1_max = max(F1),
    P_mean   = mean(Precision), R_mean = mean(Recall), Miss_mean = mean(Miss),
    .groups  = "drop"
  ) %>%
  arrange(Flaeche, Bedingung, desc(F1_mean))

print(makro, n = 100)
write_csv2(makro, paste0(out_tab, "02_Detektion_MAKRO.csv"))

# --- MIKRO: gepoolte TP/FP/FN -----------------------------------------------
mikro <- det %>%
  group_by(Basis, Bedingung, Flaeche) %>%
  summarise(TP = sum(TP), FP = sum(FP), FN = sum(FN), .groups = "drop") %>%
  mutate(
    Precision = TP / (TP + FP),
    Recall    = TP / (TP + FN),
    F1        = 2 * TP / (2 * TP + FP + FN)
  )
write_csv2(mikro, paste0(out_tab, "02_Detektion_MIKRO.csv"))

# ============================================================
# PRIMAERVERGLEICH: nur Standard-Bedingung (CV vs OD)
# ============================================================
std <- det %>% filter(Bedingung == "Standard")

# --- Plot 1: Precision-Recall-Raum ------------------------------------------
# OD sammelt sich oben rechts (hohe P + R), CV streut nach unten/links.
p_pr <- ggplot(std, aes(Recall, Precision, colour = Basis, shape = Flaeche)) +
  geom_point(size = 3, alpha = 0.85) +
  geom_text(aes(label = Versuch), size = 2.6, vjust = -1, show.legend = FALSE) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  theme_bw() +
  labs(title = "Detektion im Precision-Recall-Raum (Standard)",
       x = "Recall", y = "Precision", colour = "Methode", shape = "Flaeche")
ggsave(paste0(out_plot, "02_PR_Raum_Standard.png"), p_pr,
       width = 8, height = 7, dpi = 300)

# --- Plot 2: F1 je Versuch (zeigt die Standort-Streuung) --------------------
p_f1 <- ggplot(std, aes(Versuch, F1, fill = Basis)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~ Flaeche) +
  ylim(0, 1) +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 30, hjust = 1)) +
  labs(title = "F1 je Versuch (Standard) - CV standortabhaengig, OD stabil",
       x = NULL, y = "F1", fill = "Methode")
ggsave(paste0(out_plot, "02_F1_je_Versuch_Standard.png"), p_f1,
       width = 10, height = 5, dpi = 300)

# --- Cross-Level: Miss-Rate erklaert die Untererfassung (Schale) ------------
miss_cv <- std %>%
  filter(Basis == "CV", Flaeche == "Schale") %>%
  select(Versuch, Recall, Miss, Precision) %>%
  arrange(desc(Miss))
print(miss_cv)
write_csv2(miss_cv, paste0(out_tab, "02_CV_MissRate.csv"))

# ============================================================
# ABLATION: F1 nach Bedingung x Methode (Schale)
# ============================================================
p_abl <- ggplot(makro %>% filter(Flaeche == "Schale"),
                aes(Bedingung, F1_mean, fill = Basis)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_errorbar(aes(ymin = pmax(0, F1_mean - F1_sd), ymax = F1_mean + F1_sd),
                position = position_dodge(width = 0.8), width = 0.2) +
  ylim(0, 1) +
  theme_bw() +
  labs(title = "Ablation: F1 nach Bedingung (Schale, Makro-Mittel +/- SD)",
       subtitle = "Standard = CC/volle Aufloesung | GSD_2m = simulierte 2 m | nichtCC = ohne Farbkorrektur",
       x = NULL, y = "F1", fill = "Methode")
ggsave(paste0(out_plot, "02_Ablation_F1.png"), p_abl,
       width = 8, height = 5, dpi = 300)
