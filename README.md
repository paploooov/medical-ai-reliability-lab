# THORAXIS

**Forschungsmodelle für Pneumonie-Klassifikation und Zuverlässigkeit auf Thorax-Röntgenbildern.** THORAXIS 512-R1 basiert auf MobileNetV3-Small mit ImageNet-Vortraining; im Projekt wurden die Klassifikationsschicht und Teile des Encoders trainiert. Architektur und Vortraining stammen aus Torchvision.

## Hauptergebnis: Die offizielle Aufteilung, nicht das Modell

Wir haben dasselbe Modell 30-mal identisch trainiert: 5-mal auf der offiziellen Aufteilung des Kermany-Datensatzes und 25-mal auf fünf zufälligen Neuaufteilungen derselben Bilder, bei denen die Bilder eines Kindes zusammenbleiben. Protokoll, alle Modelle und der Auswertungscode lagen auf GitHub, bevor es Testergebnisse gab.

![Spezifität und Fehlalarme: offizielle Aufteilung gegen Neuaufteilung](reports/original_512/thoraxis_30/paper_figure.png)

- **Spezifität:** offiziell 93,7 % auf den Kalibrierungsdaten, aber nur **49,0 %** im Test. Nach der Neuaufteilung 92,5 % → **92,3 %**.
- **Fehler unter den 80 % sichersten Fällen:** 11,3 % gegen 0,6 %, Unterschied **+10,7 Prozentpunkte**. Alle 25 Vergleiche zeigen in dieselbe Richtung.
- **Konfidenz schützt nicht:** Von den Normalbildern, die das Modell „sicher“ annimmt, sind offiziell **43,8 %** Fehlalarme, nach der Neuaufteilung 1,1 %.
- Ein separates Netz erkennt allein am Bild, ob ein gesundes Röntgenbild aus dem offiziellen Test- oder Trainingsbestand stammt (AUROC 0,87).

**Grenzen:** Neuaufteilung ändert Training und Test gleichzeitig, also kein kausaler Nachweis. Dateinamen-Gruppen sind keine bestätigten Patienten. Die externe Prüfung auf VinDr-PCXR (anderes Kinderkrankenhaus) ist vorbereitet, aber noch nicht gelaufen.

[**Paper-Entwurf (Englisch)**](paper/THORAXIS_paper.md) · [Protokoll](docs/THORAXIS_STUDIENPROTOKOLL.md) · [H1/H2-Bericht](docs/THORAXIS_H1_H2.md) · [Herkunft und Interpolation](docs/THORAXIS_ETAPPE3.md) · [Entscheidungen](docs/ENTSCHEIDUNGEN.md) · Zahlen nachrechnen: `python scripts/build_thoraxis_paper_numbers.py --check-only`

## Frühere Forschungsstände

| Gespeicherter Forschungsstand | Wichtigstes Ergebnis |
|---|---|
| THORAXIS 512-R1, interner Test | AUROC **0,967**, Accuracy **82,7 %**, Spezifität **54,5 %** |
| THORAXIS 224-Linear, externer Test | AUROC **0,673** gegen textbasiertes „No finding“ |
| 512px-Vorverarbeitung | Center Crop verändert **17,5 %** der Entscheidungen |

Die externen Werte validieren ein anderes Modell als 512-R1. Patientenunabhängigkeit und klinische Eignung sind nicht nachgewiesen; hohe Konfidenz schützt extern nicht zuverlässig vor Fehlern.

**[Alle bisherigen Teilstudien: VORARBEITEN](docs/VORARBEITEN.md)** · [Modellkarte](docs/THORAXIS_MODEL_CARD.md) · [Roadmap](ROADMAP.md)

```bash
make reproduce-512
```

Linux/Python 3.12, CPU: Training, Modellwahl, Kalibrierung und Export; Testauswertung optional und bislang nicht im Reproduktionslauf ausgeführt. Gemessen: **15,17 Minuten, 1,16 GiB Peak-RAM**, mit lokal bereitgestelltem Originalarchiv; [Anleitung und Grenzen](docs/reproduction-512/README.md).

**Alte Berichte:** [Ergebnisberichte und Daten](reports/) · [Historisches Archiv](docs/archive/) · [Historische Verweisdateien](docs/research/).

[Zitieren](CITATION.cff) · [Lizenzen und Gewichte-Freigabe](docs/LICENSING.md) · [Checkpoint-Veröffentlichungsprüfung](docs/reproduction-512/RELEASE_REVIEW.md). Entwicklung und Dokumentation mit KI-Assistenz; kein klinisch freigegebenes Diagnoseprodukt.
