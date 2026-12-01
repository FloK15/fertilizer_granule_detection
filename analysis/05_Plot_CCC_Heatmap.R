# 05_Plot_CCC_Heatmap.R
# Masterarbeit Koeck: Abb. 57
# Original: Korrektur_Versuch3/0_RScripts/12_Plot_CCC_Heatmap.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

Sys.setlocale("LC_ALL", "C.utf8")
library(readr)
library(dplyr)
library(tidyr)
library(ggplot2)
library(purrr)
library(tibble)

basis <- "data/results/"
out_png <- "output/figures/Abb_CCC_Heatmap_Anzahl.png"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

versuche <- paste0("Versuch", 1:5)
pos_levels <- c(paste0("L", 9:1), "0", paste0("R", 1:9))

versuch_nr <- setNames(1:5, paste0("Versuch", 1:5))

# --- 1) Alle Versuche laden --------------------------------------------------
daten <- map_dfr(versuche, function(v) {
  read_csv2(paste0(basis, "Daten", v, ".csv")) %>%
    mutate(Versuch = v)
}) %>%
  mutate(
    Versuch      = as.factor(Versuch),
    Wiederholung = as.factor(Wiederholung),
    Methode      = as.factor(Methode),
    Parameter    = as.factor(Parameter),
    Position     = factor(Position, levels = pos_levels),
    Wert         = as.numeric(Wert)
  )


# Versuch 3: nur 39 Schalen ausgelegt -> aufgefuellte Positionen L7/R7 fuer Positionsvergleiche ausschliessen
daten <- daten %>% filter(!(Versuch == "Versuch3" & as.character(Position) %in% c("L7", "R7")))

# --- 2) Lin's Concordance Correlation Coefficient ---------------------------
ccc <- function(x, y) {
  ok <- complete.cases(x, y); x <- x[ok]; y <- y[ok]; n <- length(x)
  mx <- mean(x); my <- mean(y)
  sx <- sum((x - mx)^2) / n
  sy <- sum((y - my)^2) / n
  sxy <- sum((x - mx) * (y - my)) / n
  2 * sxy / (sx + sy + (mx - my)^2)
}

ccc_paar <- function(df, methode, referenz, param) {
  w <- df %>%
    filter(Parameter == param, Methode %in% c(methode, referenz)) %>%
    select(Wiederholung, Position, Methode, Wert) %>%
    pivot_wider(names_from = Methode, values_from = Wert) %>%
    rename(mess = !!methode, ref = !!referenz) %>%
    filter(!is.na(mess), !is.na(ref))
  ccc(w$mess, w$ref)
}

vergleiche <- tribble(
  ~methode,   ~referenz,  ~label,
  "Schale",   "SchaleGT", "Schale",
  "Matte",    "MatteGT",  "Matte",
  "SchaleCV", "SchaleGT", "SchaleCV",
  "MatteCV",  "MatteGT",  "MatteCV",
  "SchaleOD", "SchaleGT", "SchaleOD",
  "MatteOD",  "MatteGT",  "MatteOD"
)

# --- 3) CCC je Verfahren und Versuch -----------------------------------------
je_versuch <- map_dfr(versuche, function(v) {
  dfx <- daten %>% filter(Versuch == v)
  pmap_dfr(vergleiche, function(methode, referenz, label) {
    tibble(Versuch = v, Label = label, CCC = ccc_paar(dfx, methode, referenz, "Anzahl"))
  })
}) %>%
  mutate(
    VersuchNr = versuch_nr[Versuch],
    VersuchNr = factor(VersuchNr, levels = 1:5),
    Label = factor(Label, levels = rev(c("Schale", "Matte", "SchaleCV", "MatteCV", "SchaleOD", "MatteOD"))),
    Label_txt = sprintf("%.2f", CCC),
    txt_col = ifelse(CCC < 0.25 | CCC > 0.85, "white", "black")
  )

write_csv2(je_versuch, "output/tables/05_CCC_je_Verfahren_und_Versuch.csv")

# --- 4) Heatmap ---------------------------------------------------------------
p <- ggplot(je_versuch, aes(x = VersuchNr, y = Label, fill = CCC)) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(aes(label = Label_txt, color = txt_col), fontface = "bold", size = 4.2) +
  scale_color_identity() +
  scale_fill_distiller(palette = "RdYlGn", direction = 1, limits = c(0, 1), name = "CCC") +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_discrete(expand = c(0, 0)) +
  labs(title = "CCC je Verfahren und Versuch (Kornanzahl)", x = "Versuch", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    panel.grid = element_blank(),
    axis.ticks = element_blank()
  )

ggsave(out_png, plot = p, width = 8, height = 4.6, dpi = 200)
cat("saved:", out_png, "\n")
