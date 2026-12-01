# 04_Plot_Bias_LoA_Anzahl.R
# Masterarbeit Koeck: Abb. 56
# Original: Korrektur_Versuch3/0_RScripts/11_Plot_Bias_LoA_Anzahl.R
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
out_png <- "output/figures/Abb_Bias_LoA_Anzahl.png"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

versuche <- paste0("Versuch", 1:5)
pos_levels <- c(paste0("L", 9:1), "0", paste0("R", 1:9))

# --- 1) Alle Versuche laden (wie 00_Setup_und_Uebereinstimmung.R) -----------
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

# --- 2) Bias / 95%-LoA fuer ein Methoden/GT-Paar (Bland-Altman) -------------
agreement <- function(df, methode, referenz, param) {
  w <- df %>%
    filter(Parameter == param, Methode %in% c(methode, referenz)) %>%
    select(Wiederholung, Position, Methode, Wert) %>%
    pivot_wider(names_from = Methode, values_from = Wert) %>%
    rename(mess = !!methode, ref = !!referenz) %>%
    filter(!is.na(mess), !is.na(ref))

  diff <- w$mess - w$ref
  bias <- mean(diff)
  sd_d <- sd(diff)

  tibble(
    Methode   = methode,
    Referenz  = referenz,
    Parameter = param,
    n         = length(diff),
    Bias      = bias,
    LoA_unten = bias - 1.96 * sd_d,
    LoA_oben  = bias + 1.96 * sd_d
  )
}

# --- 3) Die vier Verfahren (Anzahl-Ebene) -----------------------------------
vergleiche <- tribble(
  ~methode,   ~referenz,  ~label,             ~gruppe,
  "Schale",   "SchaleGT", "Schale (manuell)", "manuell",
  "Matte",    "MatteGT",  "Matte (manuell)",  "manuell",
  "SchaleCV", "SchaleGT", "SchaleCV",         "CV",
  "MatteCV",  "MatteGT",  "MatteCV",          "CV",
  "SchaleOD", "SchaleGT", "SchaleOD",         "OD",
  "MatteOD",  "MatteGT",  "MatteOD",          "OD"
)

# --- 4) Je Versuch rechnen, dann ueber die 5 Versuche mitteln ---------------
je_versuch <- map_dfr(versuche, function(v) {
  dfx <- daten %>% filter(Versuch == v)
  pmap_dfr(vergleiche, function(methode, referenz, label, gruppe) {
    agreement(dfx, methode, referenz, "Anzahl") %>%
      mutate(Versuch = v, Label = label, Gruppe = gruppe, .before = 1)
  })
})

mittel <- je_versuch %>%
  group_by(Label, Gruppe) %>%
  summarise(
    Bias      = mean(Bias),
    LoA_unten = mean(LoA_unten),
    LoA_oben  = mean(LoA_oben),
    .groups = "drop"
  ) %>%
  mutate(
    Label = factor(Label, levels = rev(c(
      "Schale (manuell)", "Matte (manuell)",
      "SchaleCV", "MatteCV",
      "SchaleOD", "MatteOD"
    ))),
    Gruppe = factor(Gruppe, levels = c("manuell", "CV", "OD")),
    Label_txt = sprintf("%+.1f", Bias)
  )

write_csv2(mittel, "output/tables/04_Bias_LoA_Anzahl_Mittel.csv")

# --- 5) Plot -----------------------------------------------------------------
p <- ggplot(mittel, aes(x = Bias, y = Label, color = Gruppe)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  geom_errorbarh(aes(xmin = LoA_unten, xmax = LoA_oben), height = 0.15, linewidth = 0.9) +
  geom_point(size = 4, stroke = 0.8, fill = "white", shape = 21) +
  geom_text(aes(x = LoA_oben, label = Label_txt), hjust = -0.25, size = 3.6, fontface = "bold",
            color = "black") +
  scale_color_manual(values = c("manuell" = "grey50", "CV" = "#d62728", "OD" = "#1f77b4")) +
  scale_x_continuous(limits = c(-90, 95)) +
  labs(
    title = "Bias und 95-%-Übereinstimmungsgrenzen (LoA)",
    subtitle = "der vier Verfahren gegenüber der Ground Truth (Ø 5 Versuche)",
    x = "Differenz zur Ground Truth (Kornanzahl)", y = NULL, color = NULL
  ) +
  theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, size = 10),
    panel.grid.minor = element_blank(),
    legend.position = c(0.88, 0.18),
    legend.background = element_rect(color = "grey70", linewidth = 0.3)
  )

ggsave(out_png, plot = p, width = 8.8, height = 5.2, dpi = 200)
cat("saved:", out_png, "\n")
print(mittel)
