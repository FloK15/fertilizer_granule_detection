# 07_Querverteilung_VK.R
# Masterarbeit Koeck: VK nach EN 13739-2 und zertifizierbare Arbeitsbreite (Tabellen)
# Original: 0_RScripts/07_Querverteilung_VK.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

# ============================================================
# 07_Querverteilung_VK.R
# Querverteilungs-Variationskoeffizient (VK) nach EN 13739-2 / ISO 5690-1
#
# AGGREGATION (ISO 5690-1): je Behaelter die Masse durch die Anzahl der Laeufe
# teilen -> mittlere Menge pro Lauf -> Histogramm (Querprofil) -> DANN VK.
# => Profile ZUERST ueber die Wiederholungen mitteln, nicht die VKs.
#
# VK ist arbeitsbreiten-abhaengig: Spreadmuster um Vielfache der Arbeitsbreite
# verschieben, ueberlappen (EN 13739-2). Agronomisch relevant = VK bei der
# tatsaechlich gefahrenen Arbeitsbreite je Versuch. VK < 15 % = korrekt.
#
# BENENNUNG: "VK" = Variationskoeffizient. "CV" = Computer-Vision-Bildpipeline.
#
# GRENZSTREUEN (Versuch 4, links): asymmetrisch -> symmetrisches Overlap-Modell
# NICHT gueltig. Nur relativer Methodenvergleich; Zertifizierung ausgeschlossen.
#
# LIMITIERUNG: 3-m-Raster -> Arbeitsbreiten nur in 3-m-Schritten (ohne
# Interpolation; sparse-tray-Problem, vgl. Jones et al. 2008).
# ============================================================

library(readr); library(dplyr); library(tidyr)
library(ggplot2); library(purrr); library(stringr); library(tibble)

basis    <- "data/results/"
out_tab  <- "output/tables/"
out_plot <- "output/figures/"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

versuche         <- paste0("Versuch", 1:5)
pos_levels       <- c(paste0("L", 9:1), "0", paste0("R", 1:9))
tray_spacing_m   <- 3
arbeitsbreiten_m <- seq(6, 36, by = 3)

betrieb <- tribble(
  ~Versuch,   ~Arbeitsbreite_soll_m, ~Grenzstreuen,
  "Versuch3",  12,                    "nein",
  "Versuch1",  21,                    "nein",
  "Versuch2",  15,                    "nein",
  "Versuch4",  15,                    "links",
  "Versuch5",  15,                    "nein"
)

daten <- map_dfr(versuche, function(v) {
  read_csv2(paste0(basis, "Daten", v, ".csv")) %>% mutate(Versuch = v)
}) %>%
  mutate(Wert = as.numeric(Wert),
         Position = factor(Position, levels = pos_levels))

# --- Overlap-VK: VK% = 100 * Stichproben-SD / Mittelwert der ueberlappten Verteilung ---
overlap_vk <- function(q, m) {
  n <- length(q)
  klasse <- ((seq_len(n) - 1) %% m) + 1
  Q <- as.numeric(tapply(q, klasse, sum))
  if (length(Q) < 2 || mean(Q) == 0) return(NA_real_)
  100 * sd(Q) / mean(Q)
}

# --- ISO-konform: Profile ZUERST ueber Wiederholungen mitteln ----------------
profil_mittel <- daten %>%
  group_by(Versuch, Methode, Parameter, Position) %>%
  summarise(Wert = mean(Wert, na.rm = TRUE), .groups = "drop") %>%
  group_by(Versuch, Methode, Parameter) %>%
  summarise(
    profil = list({
      v <- Wert[match(pos_levels, as.character(Position))]
      v[is.na(v)] <- 0
      v
    }),
    .groups = "drop"
  )

# --- VK je Arbeitsbreite (auf dem gemittelten Profil) ------------------------
vk_summary <- profil_mittel %>%
  mutate(Arbeitsbreite_m = list(arbeitsbreiten_m)) %>%
  unnest(Arbeitsbreite_m) %>%
  mutate(m  = Arbeitsbreite_m / tray_spacing_m,
         VK = map2_dbl(profil, m, overlap_vk)) %>%
  select(Versuch, Methode, Parameter, Arbeitsbreite_m, VK)

write_csv2(vk_summary, paste0(out_tab, "07_Querverteilung_VK_Sweep.csv"))

# --- Optional: Lauf-zu-Lauf-Streuung des VK (NICHT ISO-Standard, nur Robustheit) ---
vk_rep <- daten %>%
  group_by(Versuch, Methode, Parameter, Wiederholung) %>%
  summarise(profil = list({
      v <- Wert[match(pos_levels, as.character(Position))]; v[is.na(v)] <- 0; v
    }), .groups = "drop") %>%
  mutate(Arbeitsbreite_m = list(arbeitsbreiten_m)) %>%
  unnest(Arbeitsbreite_m) %>%
  mutate(VK = map2_dbl(profil, Arbeitsbreite_m / tray_spacing_m, overlap_vk)) %>%
  group_by(Versuch, Methode, Parameter, Arbeitsbreite_m) %>%
  summarise(VK_rep_sd = sd(VK, na.rm = TRUE), .groups = "drop")

# --- PRIMAERES ERGEBNIS: VK bei der eingestellten Arbeitsbreite --------------
vk_soll <- vk_summary %>%
  inner_join(betrieb, by = "Versuch") %>%
  filter(Arbeitsbreite_m == Arbeitsbreite_soll_m) %>%
  left_join(vk_rep, by = c("Versuch","Methode","Parameter","Arbeitsbreite_m")) %>%
  select(Versuch, Grenzstreuen, Arbeitsbreite_soll_m, Methode, Parameter, VK, VK_rep_sd)

write_csv2(vk_soll, paste0(out_tab, "07_VK_bei_Sollbreite.csv"))

vk_soll_wide <- vk_soll %>%
  filter(Parameter == "Gewicht",
         Methode %in% c("SchaleGT","SchaleCV","SchaleOD")) %>%
  select(Versuch, Grenzstreuen, Arbeitsbreite_soll_m, Methode, VK) %>%
  pivot_wider(names_from = Methode, values_from = VK) %>%
  mutate(dVK_CV = SchaleCV - SchaleGT,
         dVK_OD = SchaleOD - SchaleGT)
print(vk_soll_wide)
write_csv2(vk_soll_wide, paste0(out_tab, "07_VK_Sollbreite_GTvsCVvsOD.csv"))

# --- Zertifizierbare Arbeitsbreite (fragil bei nicht-monotonen Kurven!) ------
# Nur qualitativ nutzen; Versuch 4 (Randstreuen) nicht interpretierbar.
zert_breite <- vk_summary %>%
  arrange(Versuch, Methode, Parameter, Arbeitsbreite_m) %>%
  group_by(Versuch, Methode, Parameter) %>%
  summarise(zert_Breite_m = {
      d <- dplyr::cumall(VK < 15)
      if (any(d)) max(Arbeitsbreite_m[d]) else NA_real_
    }, .groups = "drop") %>%
  left_join(betrieb, by = "Versuch") %>%
  mutate(Hinweis = if_else(Grenzstreuen != "nein",
    "Grenzstreuen: asymmetrisch -> Overlap-Zertifizierung NICHT gueltig", ""))

write_csv2(zert_breite, paste0(out_tab, "07_Zertifizierbare_Arbeitsbreite.csv"))

# --- Plot -------------------------------------------------------------------
label_methode <- c(Schale="Schale (ISO 5690)", SchaleGT="GT (Bild)",
                   SchaleCV="CV (Bild)", SchaleOD="OD (Bild)")

plot_dat <- vk_summary %>%
  filter(Parameter == "Gewicht", Methode %in% names(label_methode)) %>%
  mutate(Methode = factor(label_methode[as.character(Methode)], levels = label_methode))

p_vk <- ggplot(plot_dat, aes(Arbeitsbreite_m, VK, colour = Methode, group = Methode)) +
  geom_hline(yintercept = 15, linetype = "dashed", colour = "grey40") +
  geom_vline(data = betrieb, aes(xintercept = Arbeitsbreite_soll_m),
             colour = "steelblue", linetype = "dotted", inherit.aes = FALSE) +
  geom_line(linewidth = 0.8) + geom_point(size = 1.6) +
  facet_wrap(~ Versuch) +
  scale_x_continuous(breaks = arbeitsbreiten_m) +
  theme_bw() +
  labs(x = "Arbeitsbreite [m]", y = "Querverteilungs-VK [%]", colour = "Methode",
       title = "Querverteilungs-VK nach EN 13739-2 / ISO 5690-1 (Schale, Gewicht)",
       subtitle = "gestrichelt: 15-%-Schwelle | punktiert: eingestellte Arbeitsbreite",
       caption = "Versuch 4: Randstreuen links -> nur relativer Methodenvergleich, keine Zertifizierung.")

print(p_vk)
ggsave(paste0(out_plot, "07_Querverteilung_VK_Schale_Gewicht.png"),
       p_vk, width = 12, height = 7, dpi = 300)

# ============================================================
# EINZELPASS-QUERPROFIL (Pendant zu Dreiecks-/Trapezprofil)
# Zeigt die Verteilungsform und macht die VK-Verfaelschung sichtbar:
# GT/CV/OD ueberlagert -> abgeflachter CV-Peak = Ursache des falschen VK.
# Formklassifikation (Dreieck / Trapez / M / W) direkt ablesbar.
# ============================================================

# Meter-Koordinaten der Positionen (Mitte der Fahrgasse = 0)
pos_m <- tibble(
  Position  = factor(pos_levels, levels = pos_levels),
  Abstand_m = (seq_along(pos_levels) - which(pos_levels == "0")) * tray_spacing_m
)

profil_long <- profil_mittel %>%
  filter(Parameter == "Gewicht", Methode %in% names(label_methode)) %>%
  mutate(Abstand_m = list(pos_m$Abstand_m), Wert = profil) %>%
  select(Versuch, Methode, Abstand_m, Wert) %>%
  unnest(c(Abstand_m, Wert)) %>%
  group_by(Versuch, Methode) %>%
  mutate(Menge_pct = 100 * Wert / max(Wert, na.rm = TRUE)) %>%   # Peak = 100 %
  ungroup() %>%
  mutate(Methode = factor(label_methode[as.character(Methode)], levels = label_methode))
# Alternative Normierung (bindet direkt an den VK): statt max() -> mean()
# -> y = "% des Mittelwerts", Peakhoehe kodiert dann die Ungleichmaessigkeit.

p_profil <- ggplot(profil_long, aes(Abstand_m, Menge_pct, colour = Methode)) +
  geom_vline(xintercept = 0, linetype = "dotted", colour = "grey50") +
  geom_line(linewidth = 0.7) +
  geom_point(size = 1) +
  facet_wrap(~ Versuch) +
  scale_x_continuous(breaks = seq(-27, 27, by = 6)) +
  theme_bw() +
  labs(x = "Abstand von der Mitte der Fahrgasse [m]",
       y = "Ausgebrachte Menge [% des Maximums]",
       colour = "Methode",
       title = "Einzelpass-Querverteilungsprofil (Gewicht)",
       subtitle = "je Methode auf den eigenen Maximalwert normiert")

print(p_profil)
ggsave(paste0(out_plot, "07_Querprofil_Gewicht.png"),
       p_profil, width = 12, height = 7, dpi = 300)
