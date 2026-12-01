# 08_Plot_Querprofil.R
# Masterarbeit Koeck: Abb. 58
# Original: 0_RScripts/16_Plot_Querprofil.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

Sys.setlocale("LC_ALL", "C.utf8")
library(readr); library(dplyr); library(tidyr)
library(ggplot2); library(purrr); library(tibble)

basis   <- "data/results/"
out_png <- "output/figures/Abb_Querprofil_Gewicht.png"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

versuche       <- paste0("Versuch", 1:5)
pos_levels     <- c(paste0("L", 9:1), "0", paste0("R", 1:9))
tray_spacing_m <- 3
versuch_nr     <- setNames(1:5, paste0("Versuch", 1:5))

betrieb <- tribble(
  ~Versuch,   ~Grenzstreuen,
  "Versuch3",  "nein",
  "Versuch1",  "nein",
  "Versuch2",  "nein",
  "Versuch4",  "links",
  "Versuch5",  "nein"
) %>%
  mutate(VersuchNr  = versuch_nr[Versuch],
         FacetLabel = ifelse(Grenzstreuen != "nein", paste0(VersuchNr, "*"), as.character(VersuchNr)),
         FacetLabel = factor(FacetLabel, levels = FacetLabel[order(VersuchNr)]))

daten <- map_dfr(versuche, function(v) {
  read_csv2(paste0(basis, "Daten", v, ".csv")) %>% mutate(Versuch = v)
}) %>% mutate(Wert = as.numeric(Wert))

# Abstand der Positionen von der Fahrgassenmitte
pos_m <- tibble(Position = pos_levels,
                Abstand_m = (seq_along(pos_levels) - which(pos_levels == "0")) * tray_spacing_m)

label_methode <- c(Schale = "Manuell", SchaleGT = "Ground Truth",
                   SchaleCV = "CV", SchaleOD = "OD")

# Profile zuerst ueber die Wiederholungen mitteln (wie fuer den VK), dann je Verfahren
# auf das eigene Maximum normieren -> vergleicht die Form der Querverteilung
plot_dat <- daten %>%
  filter(Parameter == "Gewicht", Methode %in% names(label_methode)) %>%
  group_by(Versuch, Methode, Position) %>%
  summarise(Wert = mean(Wert, na.rm = TRUE), .groups = "drop") %>%
  right_join(expand_grid(Versuch = versuche, Methode = names(label_methode), Position = pos_levels),
             by = c("Versuch", "Methode", "Position")) %>%
  mutate(Wert = replace_na(Wert, 0)) %>%
  left_join(pos_m, by = "Position") %>%
  group_by(Versuch, Methode) %>%
  mutate(Menge_pct = 100 * Wert / max(Wert)) %>%
  ungroup() %>%
  left_join(betrieb, by = "Versuch") %>%
  mutate(Methode = factor(label_methode[Methode],
                          levels = c("Ground Truth", "OD", "CV", "Manuell")))

col_map <- c("Ground Truth" = "black", "OD" = "#1f77b4", "CV" = "#d62728", "Manuell" = "grey50")
lty_map <- c("Ground Truth" = "solid", "OD" = "solid", "CV" = "solid", "Manuell" = "dashed")
lwd_map <- c("Ground Truth" = 1.3, "OD" = 0.8, "CV" = 0.8, "Manuell" = 0.8)

p <- ggplot(plot_dat, aes(Abstand_m, Menge_pct, colour = Methode,
                          linetype = Methode, linewidth = Methode, group = Methode)) +
  geom_vline(xintercept = 0, colour = "grey60", linetype = "dotted", linewidth = 0.6) +
  geom_line() +
  geom_point(size = 1.1) +
  facet_wrap(~ FacetLabel, nrow = 1) +
  scale_colour_manual(values = col_map) +
  scale_linetype_manual(values = lty_map) +
  scale_linewidth_manual(values = lwd_map) +
  scale_x_continuous(breaks = seq(-27, 27, 9)) +
  scale_y_continuous(breaks = seq(0, 100, 25)) +
  labs(x = "Abstand von der Fahrgassenmitte (m)", y = "Masse (% des Maximums)",
       colour = NULL, linetype = NULL, linewidth = NULL,
       caption = "* Versuch 4: Randstreuen links") +
  theme_bw(base_size = 11) +
  theme(legend.position = "top",
        strip.background = element_rect(fill = "grey90"),
        strip.text = element_text(face = "bold"),
        plot.caption = element_text(hjust = 0, face = "italic", size = 8))

ggsave(out_png, plot = p, width = 13, height = 3.6, dpi = 200)
cat("saved:", out_png, "\n")
