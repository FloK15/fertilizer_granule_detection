# 06_Validierung_Kugelmodell_Test.R
# Masterarbeit Koeck: Kugelmodell (Tabelle 12), Wilcoxon-Test OD vs. CV; benoetigt Ausgaben von 01 und 02
# Original: Korrektur_Versuch3/0_RScripts/09_Validierung_und_Test.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

# ============================================================
# 09_Validierung_und_Test.R
#
# A) KUGELMODELL-VALIDIERUNG
#    Schale (physisch gewogen, Referenz) vs SchaleGT (Flaeche -> Kugel -> Masse).
#    Prueft die Kugelannahme: Bias, RMSE, CCC, Skalenfaktor, proportionaler Bias.
#    (Nur Schale - Matte hat keine Waage-Masse.)
#
# B) INFERENZ OD vs CV ueber die 5 Versuche
#    Kernaussage haerten. WICHTIG: bei n=5 ist der kleinste erreichbare
#    zweiseitige exakte Wilcoxon-p-Wert 2*2^-5 = 0.0625 -> die 0.05 ist
#    NICHT erreichbar, selbst bei 5/5 Konsistenz. Daher:
#      - primaer: Richtungskonsistenz + Effektstaerke (mittlere Differenz)
#      - Wilcoxon (Kleinstichproben-Standard) UND paired t-Test parallel
#      - p-Werte transparent mit Untergrenze berichten
# ============================================================

library(readr); library(dplyr); library(tidyr)
library(ggplot2); library(purrr); library(stringr)

basis    <- "data/results/"
out_tab  <- "output/tables/"
out_plot <- "output/figures/"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)
versuche <- paste0("Versuch", 1:5)

ccc <- function(x, y) {
  ok <- complete.cases(x, y); x <- x[ok]; y <- y[ok]; n <- length(x)
  mx <- mean(x); my <- mean(y)
  2 * (sum((x-mx)*(y-my))/n) / (sum((x-mx)^2)/n + sum((y-my)^2)/n + (mx-my)^2)
}

# ============================================================
# TEIL A: Kugelmodell-Validierung
# ============================================================
daten <- map_dfr(versuche, ~ read_csv2(paste0(basis, "Daten", .x, ".csv")) %>%
                   mutate(Versuch = .x)) %>%
  mutate(Wert = as.numeric(Wert))


# Versuch 3: nur 39 Schalen ausgelegt -> aufgefuellte Positionen L7/R7 fuer Positionsvergleiche ausschliessen
daten <- daten %>% filter(!(Versuch == "Versuch3" & as.character(Position) %in% c("L7", "R7")))

kugel <- daten %>%
  filter(Parameter == "Gewicht", Methode %in% c("Schale", "SchaleGT")) %>%
  select(Versuch, Wiederholung, Position, Methode, Wert) %>%
  pivot_wider(names_from = Methode, values_from = Wert) %>%
  filter(!is.na(Schale), !is.na(SchaleGT)) %>%
  rename(phys = Schale, sphere = SchaleGT) %>%
  mutate(diff = sphere - phys)              # sphere - Referenz

kugel_stats <- function(df) {
  tibble(
    n            = nrow(df),
    mean_phys    = mean(df$phys),
    mean_sphere  = mean(df$sphere),
    Skalenfaktor = mean(df$sphere) / mean(df$phys),   # <1 = Unterschaetzung
    Bias         = mean(df$diff),
    RMSE         = sqrt(mean(df$diff^2)),
    CCC          = ccc(df$phys, df$sphere),
    prop_bias_slope = unname(coef(lm(diff ~ phys, data = df))[2]) # !=0 -> massenabhaengig
  )
}

kugel_out <- bind_rows(
  kugel %>% group_by(Versuch) %>% group_modify(~ kugel_stats(.x)) %>% ungroup(),
  kugel_stats(kugel) %>% mutate(Versuch = "GESAMT", .before = 1)
)
print(kugel_out)
write_csv2(kugel_out, paste0(out_tab, "06_Kugelmodell_Validierung.csv"))

# Bland-Altman: Differenz vs physische Referenz
bias <- mean(kugel$diff); sd_d <- sd(kugel$diff)
p_kugel <- ggplot(kugel, aes(phys, diff)) +
  geom_point(alpha = 0.4, size = 1) +
  geom_hline(yintercept = bias, colour = "blue") +
  geom_hline(yintercept = bias + c(-1, 1) * 1.96 * sd_d,
             linetype = "dashed", colour = "red") +
  geom_smooth(method = "lm", se = FALSE, colour = "darkgreen", linewidth = 0.6) +
  theme_bw() +
  labs(x = "Physisch gewogene Masse je Schale [g] (Referenz)",
       y = "Differenz  Kugelmodell - physisch [g]",
       title = "Kugelmodell-Validierung (Bland-Altman, alle Versuche)",
       subtitle = "blau: Bias | rot: Limits of Agreement | gruen: proportionaler Bias (lm)")
ggsave(paste0(out_plot, "06_Kugelmodell_BlandAltman.png"),
       p_kugel, width = 8, height = 6, dpi = 300)

# ============================================================
# TEIL B: Inferenz OD vs CV ueber die Versuche
# ============================================================
ueb <- read_csv2(paste0(out_tab, "01_Uebereinstimmung_alle_Versuche.csv"))
det <- read_csv2(paste0(out_tab, "02_Detektion_je_Versuch.csv"))

# CCC je Versuch (Schale), OD vs CV, fuer Anzahl und Gewicht
ccc_pair <- ueb %>%
  filter(Methode %in% c("SchaleOD", "SchaleCV")) %>%
  mutate(Basis = if_else(str_detect(Methode, "OD"), "OD", "CV")) %>%
  select(Versuch, Parameter, Basis, CCC) %>%
  pivot_wider(names_from = Basis, values_from = CCC) %>%
  transmute(Versuch, Metrik = paste0("CCC_", Parameter), OD, CV, diff = OD - CV)

# F1 je Versuch (Schale, Standard), OD vs CV
f1_pair <- det %>%
  filter(Flaeche == "Schale", Bedingung == "Standard") %>%
  select(Versuch, Basis, F1) %>%
  pivot_wider(names_from = Basis, values_from = F1) %>%
  transmute(Versuch, Metrik = "F1", OD, CV, diff = OD - CV)

paare <- bind_rows(ccc_pair, f1_pair)
write_csv2(paare, paste0(out_tab, "06_ODvsCV_Paare.csv"))

# Test + Effektstaerke je Metrik
test_ergebnis <- paare %>%
  group_by(Metrik) %>%
  summarise(
    n            = n(),
    n_OD_besser  = sum(diff > 0),
    Diff_mean    = mean(diff),
    Diff_min     = min(diff),
    Diff_max     = max(diff),
    p_wilcoxon   = suppressWarnings(wilcox.test(OD, CV, paired = TRUE, exact = TRUE)$p.value),
    p_ttest      = t.test(OD, CV, paired = TRUE)$p.value,
    .groups = "drop"
  ) %>%
  mutate(Wilcoxon_Untergrenze_n5 = 0.0625)   # zur Erinnerung im Output

print(test_ergebnis)
write_csv2(test_ergebnis, paste0(out_tab, "06_ODvsCV_Test.csv"))
