# 01_Uebereinstimmung_Kennzahlen.R
# Masterarbeit Koeck: Bias, LoA, MAE, RMSE, CCC je Verfahren und Versuch (Tabelle 10)
# Original: Korrektur_Versuch3/0_RScripts/00_Setup_und_Uebereinstimmung.R
# Arbeitsverzeichnis: Hauptordner des Repositorys (fertilizer_granule_detection.Rproj oeffnen)
# Eingabedaten: data/results/  |  Ausgaben: output/tables/, output/figures/

# ============================================================
# 00_Setup_und_Uebereinstimmung.R
# Konsolidiertes Startgeruest fuer die Auswertung
#   (1) alle 5 Versuche in EIN Long-Format
#   (2) Uebereinstimmungsanalyse (Ebene 2) gegen die Ground Truth
#       Bland-Altman (Differenz vs. Referenz, Krouwer 2008) + Lin's CCC
#       ersetzt Pearson/lm als Uebereinstimmungsmass
# ============================================================

library(readr)
library(dplyr)
library(tidyr)
library(ggplot2)
library(purrr)
library(stringr)

# --- Pfade & Versuche -----------------------------------------
basis    <- "data/results/"
out_tab  <- "output/tables/"
out_plot <- "output/figures/"

dir.create("output/tables",  recursive = TRUE, showWarnings = FALSE)
dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

versuche <- paste0("Versuch", 1:5)

pos_levels <- c(paste0("L", 9:1), "0", paste0("R", 1:9))   # transversale Ordnung

# --- 1) Alle Versuche laden -----------------------------------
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

# Sanity-Check: Schluessel (Versuch x Wiederholung x Methode x Parameter x Position)
# muss eindeutig sein. Wiederholung MUSS mitgruppiert werden, sonst zaehlt die
# Pruefung jede Position dreimal (1 je Wiederholung) und meldet Schein-Duplikate.
stopifnot(
  nrow(count(daten, Versuch, Wiederholung, Methode, Parameter, Position) %>%
         filter(n > 1)) == 0
)

# --- 2) Lin's Concordance Correlation Coefficient -------------
# Populationsform (Lin 1989); misst Abweichung von der 45deg-Linie
ccc <- function(x, y) {
  ok <- complete.cases(x, y); x <- x[ok]; y <- y[ok]; n <- length(x)
  mx <- mean(x); my <- mean(y)
  sx <- sum((x - mx)^2) / n
  sy <- sum((y - my)^2) / n
  sxy <- sum((x - mx) * (y - my)) / n
  2 * sxy / (sx + sy + (mx - my)^2)
}

# --- 3) Uebereinstimmungs-Kennzahlen fuer EIN Methoden/GT-Paar -
# Gepaart ueber (Wiederholung x Position) -> ~57 Paare je Versuch
# => stabile Limits of Agreement trotz nur 5 Versuchen
agreement <- function(df, methode, referenz, param) {
  w <- df %>%
    filter(Parameter == param, Methode %in% c(methode, referenz)) %>%
    select(Wiederholung, Position, Methode, Wert) %>%
    pivot_wider(names_from = Methode, values_from = Wert) %>%
    rename(mess = !!methode, ref = !!referenz) %>%
    filter(!is.na(mess), !is.na(ref))

  diff <- w$mess - w$ref          # Differenz gegen die Referenz (Krouwer 2008)
  n <- length(diff)
  bias <- mean(diff)
  sd_d <- sd(diff)

  tibble(
    Methode   = methode,
    Referenz  = referenz,
    Parameter = param,
    n         = n,
    Bias      = bias,
    MAE       = mean(abs(diff)),
    RMSE      = sqrt(mean(diff^2)),
    SD_Diff   = sd_d,
    LoA_unten = bias - 1.96 * sd_d,
    LoA_oben  = bias + 1.96 * sd_d,
    CCC       = ccc(w$mess, w$ref),
    Pearson   = cor(w$mess, w$ref)   # nur zum Kontrast mitgefuehrt
  )
}

# --- 4) Alle relevanten Vergleiche ----------------------------
# (Matte-Gewicht physisch existiert nicht -> nur CV/OD fuer Matte-Gewicht)
vergleiche <- tribble(
  ~methode,   ~referenz,  ~param,
  "Schale",   "SchaleGT", "Anzahl",
  "Matte",    "MatteGT",  "Anzahl",
  "SchaleCV", "SchaleGT", "Anzahl",
  "SchaleOD", "SchaleGT", "Anzahl",
  "MatteCV",  "MatteGT",  "Anzahl",
  "MatteOD",  "MatteGT",  "Anzahl",
  "Schale",   "SchaleGT", "Gewicht",
  "SchaleCV", "SchaleGT", "Gewicht",
  "SchaleOD", "SchaleGT", "Gewicht",
  "MatteCV",  "MatteGT",  "Gewicht",
  "MatteOD",  "MatteGT",  "Gewicht"
)

# --- 5) Ueber alle Versuche rechnen ---------------------------
ergebnis <- map_dfr(versuche, function(v) {
  dfx <- daten %>% filter(Versuch == v)
  pmap_dfr(vergleiche, function(methode, referenz, param) {
    agreement(dfx, methode, referenz, param) %>%
      mutate(Versuch = v, .before = 1)
  })
})

print(ergebnis, n = 100)
write_csv2(ergebnis, paste0(out_tab, "01_Uebereinstimmung_alle_Versuche.csv"))

# --- 6) Bland-Altman-Plot (Differenz vs. Referenz) ------------
bland_altman <- function(df, methode, referenz, param, versuch) {
  w <- df %>%
    filter(Versuch == versuch, Parameter == param,
           Methode %in% c(methode, referenz)) %>%
    select(Wiederholung, Position, Methode, Wert) %>%
    pivot_wider(names_from = Methode, values_from = Wert) %>%
    rename(mess = !!methode, ref = !!referenz) %>%
    filter(!is.na(mess), !is.na(ref)) %>%
    mutate(diff = mess - ref)

  bias <- mean(w$diff); sd_d <- sd(w$diff)

  ggplot(w, aes(ref, diff)) +
    geom_point(alpha = 0.6) +
    geom_hline(yintercept = bias, color = "blue") +
    geom_hline(yintercept = c(bias - 1.96 * sd_d, bias + 1.96 * sd_d),
               linetype = "dashed", color = "red") +
    theme_bw() +
    labs(
      x = paste0("Referenz (", referenz, ")"),
      y = paste0("Differenz (", methode, " - ", referenz, ")"),
      title = paste0("Bland-Altman: ", methode, " vs ", referenz,
                     " (", param, ", ", versuch, ")")
    )
}

# Beispiel (zeigt die systematische CV-Untererfassung):
# print(bland_altman(daten, "SchaleCV", "SchaleGT", "Anzahl", "Versuch1"))
# print(bland_altman(daten, "SchaleOD", "SchaleGT", "Anzahl", "Versuch1"))
