# 03_Plot_Detektionsleistung_Ablationen.R
# Masterarbeit Koeck: Abb. 55
# Original: 0_RScripts/10_Plot_Detektionsleistung_Ablationen.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

Sys.setlocale("LC_ALL", "C.utf8")
library(readr)
library(dplyr)
library(tidyr)
library(ggplot2)
library(stringr)

pfad_det <- "data/results/DatenDetection.csv"
out_png  <- "output/figures/Abb_Detektionsleistung_Ablationen.png"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

# --- Laden & Metriken neu aus TP/FP/FN rechnen (wie in 08_Detektion.R) -------
det <- read_csv2(pfad_det) %>%
  mutate(across(c(TP, FP, FN), as.integer)) %>%
  mutate(
    Basis = str_remove(Methode, "2m$|NC$"),                 # CV oder OD
    Bedingung = case_when(
      str_detect(Methode, "2m$") ~ "Flughöhe 2 m",
      str_detect(Methode, "NC$") ~ "Unkalibriert",
      TRUE                        ~ "Standard"
    ),
    Bedingung = factor(Bedingung, levels = c("Standard", "Unkalibriert", "Flughöhe 2 m")),
    Precision = TP / (TP + FP),
    Recall    = TP / (TP + FN),
    F1        = 2 * TP / (2 * TP + FP + FN)
  ) %>%
  select(Versuch, Flaeche, Basis, Bedingung, TP, FP, FN, Precision, Recall, F1)

# --- MAKRO: unggewichtetes Mittel +/- SD ueber die 5 Versuche ----------------
makro <- det %>%
  group_by(Basis, Bedingung, Flaeche) %>%
  summarise(
    n = n(),
    F1_mean = mean(F1), F1_sd = sd(F1),
    .groups = "drop"
  ) %>%
  mutate(
    Flaeche_lbl = ifelse(Flaeche == "Schale", "virtuelle Schale", "virtuelle Matte"),
    Flaeche_lbl = factor(Flaeche_lbl, levels = c("virtuelle Schale", "virtuelle Matte")),
    Basis = factor(Basis, levels = c("OD", "CV"))
  )

p <- ggplot(makro, aes(x = Bedingung, y = F1_mean, fill = Basis)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.65, color = "black", linewidth = 0.3) +
  geom_errorbar(
    aes(ymin = pmax(0, F1_mean - F1_sd), ymax = pmin(1.05, F1_mean + F1_sd)),
    position = position_dodge(width = 0.75), width = 0.2, linewidth = 0.5
  ) +
  geom_text(
    aes(y = pmin(1.05, F1_mean + F1_sd) + 0.035, label = sprintf("%.2f", F1_mean)),
    position = position_dodge(width = 0.75), size = 3.4, fontface = "bold"
  ) +
  facet_wrap(~ Flaeche_lbl) +
  scale_fill_manual(values = c("OD" = "#1f77b4", "CV" = "#d62728")) +
  scale_y_continuous(limits = c(0, 1.12), breaks = seq(0, 1, 0.2), expand = c(0, 0)) +
  labs(
    title = "Detektionsleistung (F1) über die drei Aufnahmebedingungen",
    subtitle = "(Mittelwerte über die 5 Versuche, Fehlerbalken = 1 SD)",
    x = NULL, y = "F1-Score", fill = NULL
  ) +
  theme_bw(base_size = 12) +
  theme(
    strip.text = element_text(face = "bold", size = 12),
    strip.background = element_rect(fill = "grey90"),
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, size = 10),
    panel.grid.major.x = element_blank(),
    legend.position = "right"
  )

ggsave(out_png, plot = p, width = 10.5, height = 4.6, dpi = 200)
cat("saved:", out_png, "\n")
