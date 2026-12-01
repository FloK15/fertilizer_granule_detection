# 09_Plot_Querverteilung_VK_Sweep.R
# Masterarbeit Koeck: Abb. 59
# Original: 0_RScripts/13_Plot_Querverteilung_VK_Sweep.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

Sys.setlocale("LC_ALL", "C.utf8")
library(readr); library(dplyr); library(tidyr)
library(ggplot2); library(purrr); library(stringr); library(tibble)

basis   <- "data/results/"
out_png <- "output/figures/Abb_Querverteilung_VK_Sweep.png"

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
  "Versuch2",  15,                    "nein",
  "Versuch4",  15,                    "links",
  "Versuch5",  15,                    "nein"
) %>%
  mutate(
    VersuchNr = versuch_nr[Versuch],
    FacetLabel = ifelse(Grenzstreuen != "nein", paste0(VersuchNr, "*"), as.character(VersuchNr)),
    FacetLabel = factor(FacetLabel, levels = FacetLabel[order(VersuchNr)])
  )

daten <- map_dfr(versuche, function(v) {
  read_csv2(paste0(basis, "Daten", v, ".csv")) %>% mutate(Versuch = v)
}) %>%
  mutate(Wert = as.numeric(Wert),
         Position = factor(Position, levels = pos_levels))

# --- Overlap-VK ---------------------------------------------------------------
overlap_vk <- function(q, m) {
  n <- length(q)
  klasse <- ((seq_len(n) - 1) %% m) + 1
  Q <- as.numeric(tapply(q, klasse, sum))
  if (length(Q) < 2 || mean(Q) == 0) return(NA_real_)
  100 * sd(Q) / mean(Q)
}

# --- ISO-konform: Profile zuerst ueber Wiederholungen mitteln -----------------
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
  select(Versuch, Methode, Parameter, Arbeitsbreite_m, VK) %>%
  left_join(betrieb, by = "Versuch")

# --- Plot-Daten: vier Verfahren, Parameter Gewicht ----------------------------
label_methode <- c(Schale = "Manuell", SchaleGT = "Ground Truth",
                    SchaleCV = "CV", SchaleOD = "OD")

plot_dat <- vk_summary %>%
  filter(Parameter == "Gewicht", Methode %in% names(label_methode)) %>%
  mutate(Methode = factor(label_methode[as.character(Methode)],
                           levels = c("Ground Truth", "OD", "CV", "Manuell")))

col_map <- c("Ground Truth" = "black", "OD" = "#1f77b4", "CV" = "#d62728", "Manuell" = "grey50")
lty_map <- c("Ground Truth" = "solid", "OD" = "solid", "CV" = "solid", "Manuell" = "dashed")
lwd_map <- c("Ground Truth" = 1.3, "OD" = 0.8, "CV" = 0.8, "Manuell" = 0.8)

soll_lab <- betrieb %>% mutate(lab = paste0("Sollbreite\n", Arbeitsbreite_soll_m, " m"))
grenz_lab <- betrieb %>% mutate(lab = "15 % (Grenze)")

p <- ggplot(plot_dat, aes(Arbeitsbreite_m, VK, colour = Methode,
                          linetype = Methode, linewidth = Methode, group = Methode)) +
  geom_hline(yintercept = 15, linetype = "dashed", colour = "#E69F00", linewidth = 0.6) +
  geom_vline(data = betrieb, aes(xintercept = Arbeitsbreite_soll_m),
             colour = "forestgreen", linetype = "dotted", linewidth = 0.7, inherit.aes = FALSE) +
  geom_text(data = soll_lab, aes(x = Arbeitsbreite_soll_m, y = Inf, label = lab),
            inherit.aes = FALSE, colour = "forestgreen", size = 2.8, fontface = "bold",
            vjust = 1.2, hjust = -0.05) +
  geom_text(data = grenz_lab, aes(x = -Inf, y = 15, label = lab),
            inherit.aes = FALSE, colour = "#E69F00", size = 2.6, fontface = "bold",
            vjust = -0.6, hjust = -0.05) +
  geom_line() +
  geom_point(size = 1.3) +
  facet_wrap(~ FacetLabel, scales = "free_y", nrow = 1) +
  scale_colour_manual(values = col_map) +
  scale_linetype_manual(values = lty_map) +
  scale_linewidth_manual(values = lwd_map) +
  scale_x_continuous(breaks = seq(5, 35, 5)) +
  labs(x = "Arbeitsbreite (m)", y = "VK (%)", colour = NULL, linetype = NULL, linewidth = NULL,
       caption = "* Versuch 4: Randstreuen links") +
  theme_bw(base_size = 11) +
  theme(
    legend.position = "top",
    strip.background = element_rect(fill = "grey90"),
    strip.text = element_text(face = "bold"),
    plot.caption = element_text(hjust = 0, face = "italic", size = 8)
  )

ggsave(out_png, plot = p, width = 13, height = 3.6, dpi = 200)
cat("saved:", out_png, "\n")
