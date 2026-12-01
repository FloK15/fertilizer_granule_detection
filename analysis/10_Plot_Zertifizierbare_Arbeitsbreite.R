# 10_Plot_Zertifizierbare_Arbeitsbreite.R
# Masterarbeit Koeck: Abb. 60
# Original: 0_RScripts/14_Plot_Zertifizierbare_Arbeitsbreite.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

Sys.setlocale("LC_ALL", "C.utf8")
library(readr); library(dplyr); library(tidyr)
library(ggplot2); library(purrr); library(tibble)

basis   <- "data/results/"
out_png <- "output/figures/Abb_Zertifizierbare_Arbeitsbreite.png"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

versuche         <- paste0("Versuch", 1:5)
pos_levels       <- c(paste0("L", 9:1), "0", paste0("R", 1:9))
tray_spacing_m   <- 3
arbeitsbreiten_m <- seq(6, 36, by = 3)

versuch_nr <- setNames(1:5, paste0("Versuch", 1:5))

betrieb <- tribble(
  ~Versuch,   ~Arbeitsbreite_soll_m, ~Grenzstreuen,
  "Versuch3",  12,                    "nein",
  "Versuch1",  21,                    "nein",
  "Versuch4",  15,                    "links",
  "Versuch2",  15,                    "nein",
  "Versuch5",  15,                    "nein"
) %>%
  mutate(
    VersuchNr = versuch_nr[Versuch],
    VersuchLabel = ifelse(Grenzstreuen != "nein", paste0(VersuchNr, "*"), as.character(VersuchNr)),
    VersuchLabel = factor(VersuchLabel, levels = VersuchLabel[order(VersuchNr)])
  )

daten <- map_dfr(versuche, function(v) {
  read_csv2(paste0(basis, "Daten", v, ".csv")) %>% mutate(Versuch = v)
}) %>%
  mutate(Wert = as.numeric(Wert),
         Position = factor(Position, levels = pos_levels))

overlap_vk <- function(q, m) {
  n <- length(q)
  klasse <- ((seq_len(n) - 1) %% m) + 1
  Q <- as.numeric(tapply(q, klasse, sum))
  if (length(Q) < 2 || mean(Q) == 0) return(NA_real_)
  100 * sd(Q) / mean(Q)
}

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

vk_summary <- profil_mittel %>%
  mutate(Arbeitsbreite_m = list(arbeitsbreiten_m)) %>%
  unnest(Arbeitsbreite_m) %>%
  mutate(m  = Arbeitsbreite_m / tray_spacing_m,
         VK = map2_dbl(profil, m, overlap_vk)) %>%
  select(Versuch, Methode, Parameter, Arbeitsbreite_m, VK)

zert_breite <- vk_summary %>%
  filter(Parameter == "Gewicht", Methode %in% c("Schale", "SchaleGT", "SchaleCV", "SchaleOD")) %>%
  arrange(Versuch, Methode, Arbeitsbreite_m) %>%
  group_by(Versuch, Methode) %>%
  summarise(zert_Breite_m = {
      d <- dplyr::cumall(VK < 15)
      if (any(d)) max(Arbeitsbreite_m[d]) else NA_real_
    }, .groups = "drop")

label_methode <- c(SchaleGT = "Ground Truth", SchaleOD = "OD",
                    SchaleCV = "CV", Schale = "Manuell")

plot_dat <- zert_breite %>%
  left_join(betrieb, by = "Versuch") %>%
  mutate(Methode = factor(label_methode[as.character(Methode)],
                           levels = c("Ground Truth", "OD", "CV", "Manuell")))

col_map <- c("Ground Truth" = "black", "OD" = "#1f77b4",
             "CV" = "#d62728", "Manuell" = "grey60")

# Segmente fuer die gruene Sollbreite-Linie je Versuchsgruppe
n_versuch <- nrow(betrieb)
soll_seg <- betrieb %>%
  mutate(x_center = as.numeric(VersuchLabel),
         xmin = x_center - 0.45, xmax = x_center + 0.45)

# Text "NA" fuer fehlende Balken (Versuch 3 / SchaleCV)
na_lab <- plot_dat %>% filter(is.na(zert_Breite_m))

p <- ggplot(plot_dat, aes(x = VersuchLabel, y = zert_Breite_m, fill = Methode)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.85, color = "black", linewidth = 0.3,
           na.rm = TRUE) +
  geom_text(aes(label = ifelse(is.na(zert_Breite_m), "", zert_Breite_m)),
            position = position_dodge(width = 0.9), vjust = -0.4, size = 3.2, na.rm = TRUE) +
  geom_text(data = na_lab, aes(x = VersuchLabel, y = 1, label = "NA", group = Methode),
            position = position_dodge(width = 0.9), size = 3.2, color = "black") +
  geom_segment(data = soll_seg, aes(x = xmin, xend = xmax, y = Arbeitsbreite_soll_m, yend = Arbeitsbreite_soll_m),
               inherit.aes = FALSE, colour = "forestgreen", linewidth = 1.1) +
  scale_fill_manual(values = col_map) +
  scale_y_continuous(limits = c(0, 30), breaks = seq(0, 30, 5), expand = c(0, 0)) +
  labs(
    title = "Zertifizierbare Arbeitsbreite je Versuch und Verfahren",
    subtitle = "(Schale, Gewichtsbasis; grüne Linie = Sollbreite)",
    x = NULL, y = "Zertifizierbare Arbeitsbreite (m)", fill = NULL,
    caption = "* Versuch 4: Grenzstreuen links -> Zertifizierung methodisch ungültig"
  ) +
  theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, size = 10),
    plot.caption = element_text(hjust = 0, face = "italic", size = 8),
    panel.grid.major.x = element_blank(),
    legend.position = "top"
  )

ggsave(out_png, plot = p, width = 10, height = 5.6, dpi = 200)
cat("saved:", out_png, "\n")
