# NVB – Neuronales Virtuelles Brain

NVB ist ein Forschungsprototyp für einen kontinuierlich arbeitenden,
dynamischen Neuronengraphen **ohne feste Layer, Backpropagation oder externe
KI-Bibliotheken**. Jedes virtuelle Neuron besitzt eigene veränderliche
Parameter, einen internen Zustand, Energiedynamik, lokale Vorhersage und ein
begrenztes Aktivitätsgedächtnis.

Das Projekt behauptet ausdrücklich noch kein Bewusstsein oder eigenständiges
Denken. Es schafft eine nachvollziehbare experimentelle Basis, auf der solche
Fragen über messbare Fähigkeiten statt über Bezeichnungen untersucht werden
können.

**Architekturstand 0.1:** Der Quellcode ist als erster reproduzierbarer
Forschungsstand gedacht. Er enthält keine vortrainierten Gewichte und keine
versteckten Fremdmodelle. Lokale `.nvb`-Zustände, Logs und Seed-Ledger werden
bewusst nicht versioniert; Training und Prüfung lassen sich aus dem Quellcode
neu ausführen.

## Der erste Architekturstand

- **Autonome Neuronen:** Potential, Aktivierung, Energiereserve,
  Refraktärzustand, Vorhersage, Überraschung, Aktivitätsspur und individuelle
  Dynamikparameter.
- **Asynchroner Graph:** Gerichtete Verbindungen transportieren Signale mit
  eigener Verzögerung. Es gibt keine Auswertungsreihenfolge von Layern.
- **Lokales Lernen:** Ein Neuron minimiert den Fehler seiner lokalen
  Eingangsvorhersage. Eine Verbindung verändert ihr Gewicht anhand von
  Quellspur und Überraschung des Zielneurons; sie benötigt kein globales Label.
- **Strukturplastizität:** Wiederholt nützliche Korrelationen können neue
  Verbindungen bilden, langfristig ungenutzte Verbindungen werden entfernt.
- **Neurogenese:** Anhaltende, lokal nicht erklärte Überraschung kann ein leicht
  mutiertes neues Neuron erzeugen. Diese Funktion ist konfigurier- und
  begrenzbar.
- **Eigenes NVB-Dateiformat:** Der vollständige Zustand einschließlich lokaler
  Gedächtnisse, verzögerter Signale, Strukturspuren und Zufallszustand wird in
  einer binären `.nvb`-Datei gespeichert und exakt fortgesetzt. JSON, Pickle und
  Datenbanken werden dafür nicht verwendet.
- **Impuls-Haushalt:** Jeder Knoten verteilt nur eine begrenzte Signalmenge.
  Zeitfäden und allgemeine Assoziationen besitzen getrennte lokale Reserven,
  sodass hohe Kontaktzahl nicht automatisch mehr Einfluss erzeugt.
- **Änderungs-Wettstreit:** Wortneuronen werden nach aktueller Zustandsänderung
  statt nach dauerhaft hoher Aktivität durchgelassen. Eine eigene rationale
  Funktion dämpft Gewohnheitsaktivität ohne Softmax oder feste Gewinnerzahl.
- **Zeitfaden-Fokus:** Eine über ein Sequenzneuron eintreffende Vorhersage trägt
  eine begrenzte Fokusmarke. Wiederholte lokale Wortfolge erhöht die
  Nutzungsspur des Pfades; Hintergrundaktivität erhält diese Markierung nicht.
  Die Fokuswelle wird zusammen mit noch laufenden Signalen im `.nvb`-Zustand
  gespeichert und nach einem Neustart exakt fortgesetzt.
- **Lokaler Gewichtsraum:** Die gesamte plastische Ausgangsstärke eines Neurons
  wächst nur mit der Quadratwurzel seiner Kontaktzahl. Das verhindert, dass
  Rückkopplungen allein durch Graphwachstum explodieren.
- **Kontrollierter Ruhezustand:** Beim Wechsel eines Laufzeitregimes können alte
  Impulswellen beendet werden, während Gewichte, Vorhersagen, Erfahrungen und
  Graphstruktur vollständig erhalten bleiben.
- **Bedeutungs-Siegel:** Eine beidseitig entstandene Wort–Sinnes-Beziehung wird
  als konsolidierte Erfahrung vor reinem Inaktivitätsabbau geschützt. Ihre
  Gewichte bleiben weiterhin lokal plastisch; nur vollständiges Vergessen durch
  eine vorübergehende Satzphase wird verhindert.
- **Getrennter Bedeutungsraum:** Konsolidierte Wort–Sinnes-Gewichte teilen ihr
  lokales Budget nicht mit frei wachsenden Assoziationen. Dadurch verändert
  zusätzlicher Satzkontext nicht allein durch Kontaktmenge das Verhältnis der
  erlernten Sinnesmerkmale.
- **Materialkapseln statt Gesamtdatensatz:** Rohmaterial wird einmal in das
  eigene binäre `.nvba`-Format vorbereitet. Beim Lernen werden nur wenige
  Kapseln wahlfrei von der Festplatte gelesen; das Gesamtmaterial liegt nie als
  Python-Liste im Arbeitsspeicher.
- **Intervalllernen statt Epochen:** Ein persistenter `.nvbt`-Cursor merkt die
  Position. Jedes Intervall verarbeitet eine feste Obergrenze neuer
  Erfahrungen und anschließend höchstens wenige durch lokale Unsicherheit
  angeforderte Erinnerungen. Es gibt keinen globalen Loss und kein erneutes
  Laden aller Daten.
- **Auftragskerne:** Gelöste Auftrag–Ergebnis-Erfahrungen erhalten eigene
  Episodenneuronen. Ein neuer Auftrag öffnet einen begrenzten Gedankenraum aus
  ähnlichen, bereits gelernten Episoden. Bei zu schwacher Evidenz meldet das NVB
  ehrlich „noch unbekannt“.
- **Neuronenseiten:** Inaktive Auftragskerne werden mit individuellen
  Dynamikparametern, innerem Zustand, Aktivitätsgedächtnis und angrenzenden
  Verbindungen in `.nvbp` ausgelagert. Eine Anfrage aktiviert nur wenige
  passende Seiten und konsolidiert sie anschließend wieder auf die Festplatte.
- **Schrittketten:** Explizite Folgen wie „Aufgabe A und dann Aufgabe B“ werden
  in getrennte begrenzte Gedankenräume zerlegt. Die Gesamtlösung gilt nur dann
  als bekannt, wenn jeder Teilschritt ausreichend gelernt wurde.
- **Prozedurinduktion:** Das NVB prüft mehrere gelöste Episoden nur gegen zum
  aktuellen Auftrag passende Platzhypothesen. Bestätigen unterschiedliche
  Beispiele dieselbe Operation, entsteht ein eigener Prozedurkern. So kann ein
  zuvor nie als Ergebnis gespeicherter Inhalt regelgebunden übertragen werden.
- **Selbsttragende Prozedurkerne:** Nach der Induktion speichert das
  Prozedur-Neuron Operation, variable Stellen, feste Begriffe und die Kennungen
  seiner Beweiserfahrungen in seinem eigenen Zustand. Weitere Anwendungen und
  ein Neustart benötigen die ursprünglichen Materialkapseln nicht erneut.
- **Lokale Lösungsbewertung:** Episoden und Prozedurkerne bilden eigene
  Verbindungen zu Erfolgs- und Fehlschlagsneuronen. Wiederholte Fehlschläge
  senken nur den beteiligten Pfad; bestätigte Pfade gewinnen Zuverlässigkeit.
  Unterschreitet ein Prozedurpfad seine lokale Sicherheitsgrenze, tritt er
  zurück, statt die gelernte Regel weiter blind anzuwenden.
- **Kontinuierliches Gesprächslernen:** Ein zustandsbehafteter Dialogkern ordnet
  eine Eingabe über eigene Intent-Neuronen als Auftrag, Aussage, Rückmeldung
  oder Korrektur ein. Aussagen werden sofort zu Textkapseln, unbekannte
  Antworten können im nächsten Gesprächszug gelernt und benutzte Lösungswege
  mit „richtig“ oder „falsch“ lokal bewertet werden.
- **Unicode-Schreibgedächtnis:** Erkennung und Regelvergleich verwenden eine
  normalisierte Form, während die tatsächlich erlebte Schreibweise getrennt
  erhalten bleibt. Dadurch überleben `Ä Ö Ü ä ö ü ß`, Akzente und
  Groß-/Kleinschreibung sowohl Prozedurausgaben als auch `.nvb`-Neustarts.
- **Semantische Faktenneuronen:** Explizite Kopula-, Eigenschafts-, Kategorie-
  und Vergleichsaussagen werden in getrennte Bedeutungsneuronen zerlegt.
  Pronomen wie `beides` können sich dabei auf das zuvor erkannte Begriffspaar
  beziehen; `trotzdem` erzeugt einen eigenen Kontrastknoten zwischen den
  beteiligten Fakten.
- **Kompositionale Satzantworten:** Bei einer Frage sammelt das NVB passende
  Fakten im Graphen und bildet daraus einen neuen Antwortsatz. Der Inhalt wird
  nicht als fertige Trainingsantwort nachgeschlagen. Der benutzte semantische
  Schlussfolgerungspfad kann anschließend wie eine Prozedur lokal bestätigt
  oder abgeschwächt werden.
- **Gestreamter Graphzustand:** Auch `.nvb` wird blockweise und atomar
  geschrieben sowie blockweise validiert und gelesen. Große Neuronen-,
  Verbindungs-, Ereignis- und Wachstumsblöcke werden nicht mehr als vollständige
  zusätzliche Bytekopie im RAM gehalten.
- **Geschlossener Erfahrungszyklus:** Wahrnehmung, Situationsprototyp,
  Handlung, erwartete Folge und wirklich beobachtetes Ergebnis bilden eigene
  Neuronen. Jeder Handlungspfad führt getrennte Häufigkeit, Mittelwert,
  Abweichung, Vertrauen und Vorhersagefehler. Es gibt keinen globalen Loss.
- **Neugier und zeitliche Verantwortung:** Unbekannte Folgen erzeugen lokalen
  Erkundungsdruck. Ein später Erfolg oder Fehlschlag wirkt mit abnehmender
  Stärke auf die tatsächlich vorausgegangenen Handlungspfade zurück.
- **Begrenztes Handlungswissen:** Nur eine begrenzte Zahl ähnlicher Pfade wird
  je Entscheidung aktiviert. Handlungspfade besitzen eine harte Obergrenze;
  schwache Pfade werden samt ihren Folgeknoten konsolidiert.
- **MiniGrid-Brücke:** MiniGrid dient ausschließlich als Außenwelt. Sichtfeld,
  Blickrichtung und Missionswörter werden zu eigenen NVB-Wahrnehmungen.
  Aktionswahl, Gedächtnis, Vorhersage und Lernen bleiben im eigenen Graphen.
- **Kompositionale Objektaufgaben:** Eine eigene Textwelt zerlegt einen Auftrag
  nicht in eine fest hinterlegte Lösung, sondern in die erlernten Rollen
  Quellobjekt und Bezugsobjekt. Deutsche und englische Merkmalswörter werden
  durch beobachtete Handlungsfolgen an Objektmerkmale gebunden. So können
  bekannte Einzelbeziehungen in zuvor nie gemeinsam gezeigten Aufträgen
  zusammengesetzt werden.

## Schnellstart

Voraussetzung ist Python 3.11 oder neuer. Eine Installation von Abhängigkeiten
ist nicht nötig.

```bash
python -m unittest discover -v
python3 main.py prepare training_material.nvbsrc training_material.nvba
python3 main.py train training_material.nvba --units 8 --recall 2
python3 main.py ask training_material.nvba "nenne mir das gegenteil von kalt"
python3 main.py teach training_material.nvba \
  "nenne die farbe einer banane" "gelb"
python3 main.py ask training_material.nvba "welche farbe hat eine banane"
python3 main.py judge training_material.nvba \
  "welche farbe hat eine banane" "gelb"
python3 main.py chat training_material.nvba
python3 main.py ui
python3 main.py minigrid --episodes 200 --evaluations 20
python -m nvb.experiment --cycles 160
```

`prepare` liest die Quelle fortlaufend und erzeugt das wahlfrei lesbare Archiv.
Ein vorhandenes Archiv wird geschützt, weil ein Überschreiben seine mit Cursor
und Neuronenseiten verknüpfte Identität ersetzen würde. Nur ein bewusstes
`prepare ... --force` hebt diesen Schutz auf.
`train` führt genau **ein** begrenztes Intervall aus und speichert sowohl den
lebenden Graphen in `nvb_state.nvb` als auch die Archivposition in
`nvb_training.nvbt`. Ein weiterer Aufruf setzt dort fort. `ask` verwendet nur
bereits gelernte Auftragserfahrungen und speichert die dabei entstandene
Graphaktivität wieder im NVB-Zustand.

`teach` hängt eine neue Aufgabe mit beobachtetem Ergebnis atomar an dasselbe
Archiv an, prägt sofort einen Auftragskern und lagert ihn als Neuronenseite aus.
Die Archividentität bleibt dabei stabil: vorhandene Cursor und Seiten werden
nicht ungültig. Eine spätere ähnlich formulierte Anfrage kann die neue
Erfahrung abrufen. Das Ergebnis wird weiterhin als Erfahrung behandelt, nicht
als globales Trainingslabel.

`judge` führt den Auftrag zunächst wirklich aus und vergleicht die Antwort erst
danach mit dem beobachteten Ergebnis. Der benutzte Episoden- oder Prozedurpfad
erhält eine lokale Erfolgs- beziehungsweise Fehlschlagsspur. Bei einem
Fehlschlag wird die Korrektur zusätzlich als neue Erfahrung konsolidiert; es
gibt weiterhin keinen globalen Loss über das Modell.

`chat` hält den unmittelbaren Gesprächskontext im laufenden Prozess. Das NVB
entscheidet selbst, ob eine Eingabe als Aufgabe ausgeführt oder als Aussage
aufgenommen wird. Nach einer Antwort verstärkt `richtig` den verwendeten Pfad.
Bei `falsch` fragt das NVB nach der korrekten Antwort, legt daraus sofort eine
neue Auftragserfahrung an und speichert Graph, Archiv und Neuronenseite. Eine
noch unbekannte Aufgabe wird genauso im direkt folgenden Zug gelehrt.

```text
Du> Was ist die Farbe von Saphir?
NVB> Das kann ich noch nicht ausreichend loesen. Bitte nenne mir direkt die richtige Antwort.
Du> blau
NVB> Gelernt: Was ist die Farbe von Saphir? -> blau
Du> Was ist die Farbe von Saphir?
NVB> blau
Du> richtig
NVB> Die erfolgreiche Lösung wurde lokal bestärkt.
```

Mit `lerne: Auftrag => Antwort` kann im Gespräch außerdem bewusst eine direkte
Erfahrung angelegt werden. `/status`, `/help` und `/exit` steuern nur die
Sitzung und werden nicht als Lernmaterial gespeichert.

Eine Aussage kann im Gespräch unmittelbar Bedeutungswissen bilden:

```text
Du> Wasser ist flüssiger als Cola, trotzdem sind beides flüssige Getränke.
NVB> ... Dabei entstanden 5 semantische Fakten und 1 Diskursverbindung.
Du> Was haben Wasser und Cola gemeinsam?
NVB> Wasser und Cola sind flüssig und gehören beide zur Kategorie Getränk. Wasser ist flüssiger als Cola.
```

Der Antwortsatz stand nicht als Aufgabe-Ergebnis-Paar im Archiv. Er wurde aus
den getrennt gespeicherten Fakten `hat Eigenschaft`, `ist Kategorie` und
`mehr ... als` zusammengesetzt.

## Textbasierte Objektwelt

Die eigene Objektwelt prüft den nächsten Schritt über MiniGrid hinaus. Drei
bei jeder Episode neu benannte Kunstobjekte besitzen unterschiedliche
Merkmale. Ein Auftrag wie „Lege das kalte Objekt neben das Getränk“ wird als
zweistufige Handlung gelöst: erst das beschriebene Quellobjekt wählen, danach
das passende Bezugsobjekt. Welche Auswahl richtig ist, steht niemals in der
Wahrnehmung. Das NVB erhält nur die wirklich beobachtete positive oder negative
Folge seiner Handlung.

```bash
.venv/bin/python main.py textworld-train --speed-mode
.venv/bin/python main.py textworld-test --speed-mode
```

Das Training verwendet feste Lehr-Seeds und baut die Hilfe anschließend über
neue reduzierte und vollständig autonome Episoden ab. Die Prüfung ist strikt
schreibgeschützt und verwendet andere Seeds, unbekannte Kunstnamen, andere
deutsche und englische Satzschablonen sowie Begriffspaare, die im Training nie
gemeinsam vorkamen. Der SHA-256-Vergleich vor und nach dem Test bestätigt, dass
die `.nvb`-Datei dabei unverändert blieb. Das Beherrschungskriterium bezieht
sich auf das letzte Lernfenster; frühe Erkundungsfehler verfälschen dadurch
nicht den aktuellen Fähigkeitsstand. Vollständige Einzelentscheidungen stehen
in den abgeleiteten `.nvblog`-Dateien.

Beim lokalen Referenzlauf erreichte der gespeicherte Zustand nach dem
Hilfsabbau 89 von 100 autonomen Trainingsaufgaben. Ein anschließend ergänzter,
domänenneutraler Selektivitätsmechanismus dämpft gemeinsame
Hintergrundmerkmale und priorisiert kausale Beziehungen, die Erfolg und
Fehlschlag tatsächlich unterscheiden. Ein neuer, lernfreier Testlauf auf 120
weiteren unbekannten Seeds löste 120 von 120 Aufgaben; die Modelldatei blieb
dabei byteidentisch. Das ist ein reproduzierbarer Benchmarkbefund für diese
begrenzte Objektwelt, kein Nachweis allgemeiner Intelligenz.

## Neuronen-Gesamtansicht

`python3 main.py ui` öffnet eine read-only Tkinter-Oberfläche ohne zusätzliche
Bibliotheken. Sie lädt den aktiven Graphen aus `.nvb` und ergänzt ihn in einer
reinen Arbeitskopie um sämtliche ausgelagerten Auftragsneuronen aus `.nvbp`.
Dadurch zeigt die Übersicht tatsächlich den gesamten bekannten Graphen, ohne
den lernenden Zustand zu verändern.

Alle Neuronen und Verbindungen werden gleichzeitig gezeichnet und nach Typ
gruppiert. Mausrad zoomt, die rechte oder mittlere Maustaste verschiebt die
Fläche. Ein Klick auf ein Neuron zeigt:

- seinen vollständigen inneren Zustand,
- alle individuellen Dynamikparameter,
- Labels und Gedächtniskapazität,
- sämtliche ein- und ausgehenden Verbindungen,
- Gewicht, Verzögerung, Nutzen und Alter jeder Verbindung,
- alle gespeicherten Frames des lokalen Aktivitätsgedächtnisses.

Die Suche markiert passende Neuronen und zentriert den ersten Treffer. Die
Ansicht kann sich bei einem atomar gespeicherten neuen NVB-Zustand automatisch
aktualisieren. Der Schalter `alle Verbindungen` beeinflusst nur die Darstellung;
der Graph selbst wird niemals verändert.

## Erfahrungslernen mit MiniGrid

MiniGrid ist eine optionale Testumgebung und keine KI-Abhängigkeit des NVB.

### Strikt getrenntes Lehr- und Testprotokoll

Für belastbare Transfermessungen werden Training und Prüfung mit zwei
verschiedenen Befehlen ausgeführt. `minigrid-train` ist der einzige der beiden
Befehle, der das Modell verändert. Pro Lernstufe durchläuft er genau diese
Reihenfolge:

1. wenige feste Lehr-Seeds werden mit vollständiger Hilfe mehrfach gezeigt,
2. neue Seeds erhalten nur noch die reduzierte Situationshilfe und alle
   Aktionen stehen zur Auswahl,
3. nochmals neue Seeds laufen ohne Lehrplatzierung, Sonderziel oder
   eingeschränkte Aktionsauswahl,
4. ausschließlich die Erfolgsquote der hilfsfreien Phase entscheidet über
   den Aufstieg.

Bereits abgeschlossene Lehr- und Reduktionsphasen sind als Neuronen im
`.nvb`-Zustand markiert und werden bei einem späteren Lauf nicht wiederholt.
Alle verwendeten Seeds stehen im eigenen Format `NVB-SEED-LEDGER 1` in einer
`.nvbseeds`-Datei. Lehr-, Reduktions-, autonome und Test-Seeds stammen aus
getrennten Namensräumen; ein bereits verwendeter Seed wird nicht erneut
vergeben.

```bash
.venv/bin/python main.py minigrid-train \
  --suite variable-navigation \
  --state nvb_minigrid.nvb \
  --speed-mode
```

`minigrid-test` verlangt eine vorhandene Modelldatei, schaltet Lernen ab und
speichert das Modell nicht. Vor und nach dem Test wird der SHA-256-Inhalt der
Datei verglichen. Die Test-Seeds wurden in keiner Trainingsphase verwendet.

```bash
.venv/bin/python main.py minigrid-test \
  --suite variable-navigation \
  --state nvb_minigrid.nvb \
  --episodes 10 \
  --speed-mode
```

Ein isolierter Evaluator klont dieselbe Welt und berechnet per vollständiger
Zustandssuche den kürzesten erfolgreichen Aktionspfad. Dieser Oracle-Pfad wird
niemals an das NVB übergeben. Ein erfolgreicher optimaler Weg erhält 1000
Punkte. Längere korrekte Wege erhalten `1000 × ideale Schritte / tatsächliche
Schritte`; Fehlschläge erhalten 0 Punkte. Das Testlog enthält ideale und
tatsächliche Aktionen, Positionsfolgen, Mehrschritte, Effizienz und Punktzahl.

### Erfahrungsbasierte Wegverfeinerung

Das NVB besitzt zusätzlich eigene Wegresonanz-Neuronen. Nach einer Episode
vergleicht es nicht mit dem Oracle, sondern ausschließlich die selbst erlebte
Zustandsfolge. Wiederholte räumliche Zustände markieren eine Schleife; deren
Handlungen verlieren lokale Resonanz. Bei einem selbst erreichten Ziel wird
die schleifenbereinigte Folge rückwärts verdichtet: Je weniger eigene Schritte
noch bis zum Ziel verblieben, desto stärker wird die betreffende Handlung in
dieser räumlichen Situation erinnert. So können kürzere erfolgreiche Wege
längere, ebenfalls erfolgreiche Umwege schrittweise verdrängen.

Zusätzlich wird eine unmittelbar entgegengesetzte Drehung als allgemeine
Zwei-Schritt-Umkehr erkannt: `links` direkt nach `rechts` (oder umgekehrt)
stellt ohne dazwischenliegenden Fortschritt denselben Zustand wieder her. Der
Abzug gilt über die generischen Aktionsmerkmale und ist deshalb nicht als
MiniGrid-Sonderfall implementiert.

### Reflektierendes Arbeitsgedächtnis

Vor jeder Handlung erzeugt das NVB nun eine explizite `THOUGHT`-Spur. Sie
enthält einen kleinen Situationsfokus, alle verfügbaren Handlungskandidaten,
die getrennten Beiträge aus erwarteter Folge, möglicher Folgehandlung,
Routenerinnerung, Erkenntnisgewinn und Schleifenrisiko sowie den Abstand
zwischen der besten und zweitbesten Möglichkeit. Daraus entsteht eine
benannte Absicht mit einer momentanen Sicherheit und nachvollziehbaren
Begründungen.

Nach der ausgeführten Handlung vergleicht eine `REFLECTION`-Spur Erwartung und
Beobachtung. Sie unterscheidet bestätigte, widerlegte, bessere und schlechtere
Folgen. Im Lernmodus entstehen dafür getrennte Situations-, Absichts-,
Erwartungs- und Reflexionsneuronen mit gerichteten Verbindungen zum wirklich
beobachteten Ergebnis. Im Testmodus wird dieselbe Abwägung nur gelesen; die
`.nvb`-Datei bleibt unverändert.

Das kurzfristige Reflexionsgedächtnis merkt sich außerdem bereits ausgeführte
Situations-Aktions-Paare innerhalb der laufenden Episode. Kehrt das NVB in
dieselbe Lage zurück, wird die zuvor gewählte Handlung als Bestandteil einer
selbst beobachteten Schleife abgewertet. Das erfasst auch mehrstufige Zyklen,
nicht nur unmittelbar entgegengesetzte Drehungen.

Diese Mechanismen sind überprüfbare Metakognition im technischen Sinn:
Situation verdichten, Alternativen abwägen, Absicht bilden, Erwartung prüfen
und das eigene Verhalten korrigieren. Sie beweisen kein subjektives Erleben
oder menschliches Bewusstsein. Die vollständigen Denk- und Reflexionsspuren
stehen nach MiniGrid-Läufen im jeweiligen `.nvblog` unter `THOUGHT` und
`REFLECTION`.

### Zeitliche Wahrnehmung und kausale Risikogrenze

Für veränderliche Welten enthält jede Beobachtung zusätzlich eine rohe
`temporal-view`-Spur. Sie nennt ausschließlich, welche sichtbaren relativen
Zellen sich seit dem vorherigen Schritt von welchem in welchen Zustand
geändert haben. Der Adapter behauptet dabei weder, welches Objekt sich bewegt
hat, noch welche Handlung richtig ist. Das NVB kann diese Vorher-Nachher-
Erfahrung zusammen mit eigener Aktion und beobachteter Folge selbst in seine
Handlungspfade aufnehmen.

Eine alte erfolgreiche Route darf eine aktuell negativ vorhergesagte Folge
nicht mehr beliebig überstimmen. Eine domänenunabhängige Risikogrenze dämpft
in diesem Fall den positiven Routenwert; eine nichtlineare Risikokosten-Spur
macht seltene, aber schwere unmittelbare Fehlschläge entscheidungswirksam.
Beides arbeitet ausschließlich mit den vom NVB erlernten Folgen. Es gibt
keine Regel wie „gehe nicht gegen eine Wand“ und keine fest codierte
MiniGrid-Lösung. Dieselbe Abwägung ist für Bewegungs-, Sprach- und
Werkzeughandlungen verwendbar und erscheint als `risikogrenze` und
`risikokosten` im `THOUGHT`-Log.

### Gemessener Stand der bewegten 5x5-Hindernisse

Am 7. November 2026 wurde Curriculum-Stufe 8 mit strikt getrennten Seeds
geprüft. Vor der Korrektur erreichte das eingefrorene Modell 6/20 unbekannte
Welten. Nach zeitlicher Wahrnehmung, Erfahrungslernen und kausaler
Risikobewertung erreichte es die autonome Trainingsfreigabe mit 36/40 (90 %).
Der anschließende, lernfreie Endtest auf weiteren unbekannten Seeds ergab
27/30 Erfolge (90 %) bei 65,4 % mittlerer Effizienz gegenüber dem isolierten
Optimalweg. Die Modelldatei blieb im Test bytegleich. Eine Rückhalteprüfung
der vorherigen statischen Hindernisstufe erzielte 20/20 bei 79,1 % mittlerer
Effizienz. Das Seed-Ledger weist zwischen sämtlichen Trainings- und Testsätzen
null Überschneidungen aus.

Damit ist Übertragung auf neue kleine Welten mit bewegten Hindernissen
experimentell belegt. Nicht belegt sind universelle Aufgabenbewältigung,
Bewusstsein oder bereits optimale Wege in jedem Fall; verbleibende Fehler
betreffen vor allem zu lange Dreh- und Wartefolgen.

Eine bereits gemeisterte Stufe kann ohne Hilfen und ohne Curriculum-Aufstieg
mit ausschließlich neuen Seeds weiter verfeinert werden:

```bash
.venv/bin/python main.py minigrid-train \
  --suite variable-navigation \
  --state nvb_minigrid.nvb \
  --refine-only --refinement-episodes 60 \
  --speed-mode
```

Die räumliche Spezialisierung greift nur, wenn der Adapter tatsächlich rohe
Objektlagen liefert. Sprach- und andere allgemeine Aktionsaufgaben verwenden
weiterhin das unabhängige allgemeine Erfahrungslernen.

Fehlerhaft gemeisterte Fähigkeiten können mit neuen Lehr-Seeds ausdrücklich
nachgeschult werden, ohne alte Seeds zu wiederholen:

```bash
.venv/bin/python main.py minigrid-train \
  --suite variable-navigation --state nvb_minigrid.nvb \
  --remediate-only --remediation-episodes 80 --speed-mode
```

Für Retentionsprüfungen lässt sich eine ältere Curriculum-Stufe gezielt und
weiterhin schreibgeschützt auswählen, beispielsweise Stufe 2:

```bash
.venv/bin/python main.py minigrid-test \
  --suite variable-navigation --state nvb_minigrid.nvb \
  --level 2 --episodes 40 --speed-mode
```
Installation und reproduzierbarer erster Lauf:

```bash
python3 -m pip install -e '.[minigrid]'
python3 main.py minigrid \
  --environment MiniGrid-Empty-5x5-v0 \
  --episodes 200 --evaluations 20 \
  --actions left,right,forward \
  --state nvb_minigrid.nvb
```

Der Befehl misst Erfolgsraten vor dem Lernen, in der ersten und letzten
Trainingsphase sowie danach. Das entstandene Handlungswissen liegt in
`nvb_minigrid.nvb` und wird beim nächsten Aufruf fortgesetzt. MiniGrid- und
NVB-UI bleiben standardmäßig geschlossen. Nur `--render` zeigt MiniGrid an;
`python3 main.py ui --state nvb_minigrid.nvb` öffnet getrennt die read-only
Neuronenansicht.

Eine sichtbare langsamere Ausführung verwendet eine zusätzliche Pause pro
Handlung:

```bash
.venv/bin/python main.py minigrid \
  --episodes 10 --evaluations 2 \
  --actions left,right,forward \
  --render --render-delay 0.30
```

Der separate Extremtest verwendet `MiniGrid-ObstructedMaze-Full-v1`: ein
3×3-Raumlabyrinth mit vier möglichen Zielbereichen, verschlossenen Türen,
blockierenden Gegenständen und Schlüsseln, die in Kisten verborgen sind. Das
NVB muss drehen, laufen, aufnehmen, ablegen und Objekte aktivieren; eine Folge
darf bis zu 3.600 Handlungen umfassen. Sein Zustand wird bewusst getrennt in
`nvb_minigrid_extreme.nvb` gespeichert.

```bash
.venv/bin/python main.py minigrid-extreme \
  --episodes 120 --evaluations 8
```

Für einen sichtbaren kurzen Einblick in Zeitlupe:

```bash
.venv/bin/python main.py minigrid-extreme \
  --episodes 1 --evaluations 1 --steps 120 \
  --render --render-delay 0.25
```

`--vary-seed` erzeugt in jeder Folge eine neue reproduzierbare Variante. Das
ist erheblich strenger als das wiederholte Lernen derselben Welt und sollte
erst als Generalisierungstest zugeschaltet werden. Ein Erfolg im einfachen
Empty-Test gilt ausdrücklich nicht als Erfolg im Extremtest.

### Variable Tests direkt in der UI

Die Neuronenansicht besitzt den Reiter **MiniGrid-Test**. Er startet den Test
nur auf Knopfdruck; beim normalen Programmstart läuft kein Training im
Hintergrund. Öffnen:

```bash
.venv/bin/python main.py ui --state nvb_minigrid.nvb
```

Das Unterkommando `ui` ist erforderlich; `python3 main.py` allein ist kein
gültiger Startbefehl. Für die MiniGrid-Oberfläche sollte außerdem der Python-
Interpreter aus `.venv` verwendet werden, weil dort MiniGrid installiert ist.

Im Reiter können Testsuite, Modell- und Logdatei, Anzahl der Trainingsfolgen,
Prüffolgen und Start-Seed gewählt werden. Optional lässt
sich die jeweilige MiniGrid-Welt sichtbar und mit einer Pause pro Handlung
ausführen. **Test starten** hält die UI benutzbar, zeigt die laufenden
Episodenmeldungen und aktualisiert nach erfolgreichem Abschluss automatisch die
Graphübersicht. **Stoppen** beendet den laufenden Test kontrolliert.

Die Neuronenansicht startet im speichersparenden Übersichtsmodus. Dabei wird
die `.nvb`-Datei validiert, aber die UI liest zunächst nur die Anzahl der
Neuronen und Verbindungen. Eine Suche lädt erst auf Anforderung das gefundene
Neuron und höchstens 120 seiner stärksten direkten Verbindungen als lokalen
Graphausschnitt. **Übersicht** verwirft diesen Ausschnitt wieder. Dadurch hält
die UI nicht zusätzlich zum Training dauerhaft den gesamten Graphen im RAM und
zeichnet nicht mehr tausende Knoten beziehungsweise hunderttausende Kanten.

Die Schwierigkeit wird nicht mehr zufällig aus der gesamten Suite gezogen.
Jede Suite besitzt ein dauerhaft im `.nvb` gespeichertes Curriculum. Ein neues
Modell beginnt immer auf Stufe 1 mit der kleinsten Welt. Erst wenn es mindestens
drei der letzten vier Trainingswelten erfolgreich löst, steigt es eine Stufe
auf. Scheitert es auf einer höheren Stufe fünfmal nacheinander, kehrt es zur
vorherigen Stufe zurück. Nach einem Neustart setzt es an seiner gespeicherten
Stufe fort. So erscheinen 16×16-, Mehrraum- und Extremwelten erst nach
nachgewiesenen Erfolgen auf den einfacheren Stufen.

Eine manuelle Maximalzahl von Schritten gibt es im variablen Test nicht mehr.
Jede Umgebung verwendet ihr eigenes, automatisch zur Weltgröße und Aufgabe
passendes Episodenbudget. Nach jeder einzelnen Trainingshandlung lernt das NVB
sofort aus Wahrnehmung, gewählter Handlung, beobachteter Folge, Zielbelohnung
oder Stillstand. Das Log weist dies als `learning=online-per-action` und das
automatische Budget je Episode als `auto_budget` aus.

Die MiniGrid-Brücke liefert dem NVB zusätzlich einen eigenen episodischen
Orientierungssinn: relative Position zum Start, Blickrichtung, Entfernung vom
Start, erstmals oder wiederholt besuchter Ort sowie die beobachtete Wirkung
der letzten Aktion. Schlüssel-, Tür- und Zielkoordinaten werden ausdrücklich
nicht mitgegeben. Das NVB muss interessante Orte weiterhin selbst finden und
die Orientierungssignale durch Erfahrung mit Handlungen verknüpfen.

Die UI zeigt während des Trainings live Erfolge, Fehlschläge, Erfolgs- und
Fehlerrate für den gesamten Lauf sowie die Quote der aktuellen Lernstufe. Der
optionale **Schnellmodus** deaktiviert Weltfenster und Aktionspause, begrenzt
den teuren Erinnerungsabruf, bündelt globale Graph-Ticks und schreibt
Checkpoints seltener. Das lokale Folgenlernen bleibt bei jeder einzelnen
Handlung aktiv.

Mit **Dauerlernen bis höchste Stufe sicher beherrscht (oder Stoppen)** wird die
eingetragene Anzahl der Trainingsfolgen ignoriert. Das NVB erzeugt fortlaufend
neue Welten auf der jeweils passenden Stufe. Auf der letzten Stufe beendet es
den Lauf selbstständig erst nach mindestens vier Erfolgen in fünf Versuchen
und speichert dafür ein eigenes `mastered`-Curriculum-Neuron. Der UI-Knopf
**Stoppen** löst einen kontrollierten Abbruch aus: Bereits nach jeder Handlung
entstandenes Wissen, die aktuelle Stufe und das Modell werden vor dem Ende in
der `.nvb`-Datei gesichert. Beim nächsten Start wird von dort fortgesetzt.

Die drei Suiten decken unterschiedliche Schwierigkeitsstufen ab:

- `variable-navigation`: zuerst Wandkontakt, Wegdrehen und das Umgehen eines
  einzelnen unbeweglichen Hindernisses; danach wechselnde Zufallsräume,
  FourRooms und dynamische Hindernisse von 5×5 bis 16×16.
- `variable-doors`: Türen, Schlüssel, Korridore und MultiRoom-Welten mit
  verschiedenen Raumzahlen und Größen. Vor der ersten Öffnungsaufgabe erlebt
  das NVB ausdrücklich, dass eine verschlossene Tür ohne Schlüssel blockiert.
- `extreme-mixed`: große Schlüssel-, Lava-, Gedächtnis-, Labyrinth- und
  prozedural erzeugte WFC-Welten. Lava wird zuerst berührt, dann wird das
  Wegdrehen und schließlich das vollständige Umgehen in 5×5 gelernt.

Die Hindernislektionen geben keine fertige Route vor. Sie stellen nur eine
eindeutige Situation her und lassen das NVB die Folge seiner eigenen Aktion
erleben: Vorwärts gegen Wand, Objekt oder verschlossene Tür ist negativ;
Vorwärts in Lava ist gefährlich; Wegdrehen ist eine erfolgreiche unmittelbare
Reaktion. Erst danach muss das NVB in einer vollständigen kleinen Welt selbst
am Hindernis vorbei zum Ziel gelangen. Position und Blickrichtung der
Lehrsituation werden bereits seed-abhängig variiert; in der autonomen Phase
steht das Objekt an einer neuen zufälligen freien Position. Drei Erfolge in
vier Folgen öffnen die nächste Stufe.

Vor den zusammengesetzten Interaktionsaufgaben erlebt das NVB ebenso, dass
`pickup`, `toggle` und `drop` ohne passende Gelegenheit wirkungslos sind. Der
Adapter meldet dabei nur beobachtbare Aktionsbedingungen und die nachträgliche
Wirkung (`succeeded` oder `failed`); er wählt keine Lösung. Das NVB legt eigene
Bedingungs- und Bedingungspaar-Neuronen an. So kann es etwa zwischen „pickup
vor leerem Feld“ und „pickup vor einem bislang ungesehenen Gegenstand“
übertragen, statt eine Aktion immer oder nie auszuführen. Nach einem
beobachteten Fehlschlag erhält die unmittelbare Wiederholung einen allgemeinen
Abzug, sodass auch spätere Sprach- oder Werkzeugaktionen neu geplant werden
können.

Ein Modell aus der vorherigen Curriculum-Version steigt beim ersten Start
einmal an dieser neuen Grundlagenstufe wieder ein. Sein Graph, seine
Handlungspfade und sein bereits vorhandenes Türwissen werden dabei nicht
gelöscht. Nach dem Speichern ist die neue Fähigkeitsstufe semantisch in der
`.nvb`-Datei markiert und normale Neustarts setzen exakt dort fort.

Für größere Flächen führt der Erfahrungsagent zusätzlich eine eigene
Langzeit-Ursachenspur. Neu entdeckte Positionen, Änderungen am getragenen
Objekt und erfolgreiche Interaktionen werden als wichtige Wegpunkte markiert.
Wird erst viele Schritte später ein Ziel erreicht, verteilt das NVB einen
abklingenden Erfolgsanteil auf bis zu 96 solcher Wegpunkte zurück. Diese Werte
liegen in den jeweiligen Handlungspfad-Neuronen und bleiben in der `.nvb`-
Datei erhalten. Das ist noch kein bewusstes Denken, aber ein überprüfbarer
eigener Mechanismus, durch den frühe Entscheidungen in langen Wegen spätere
Handlungswahlen beeinflussen.

Vor jeder MiniGrid-Handlung bildet der Adapter außerdem drei rohe lokale
Möglichkeiten ab: das sichtbare Feld voraus und die Felder, die nach einer
Links- oder Rechtsdrehung voraus lägen. Das NVB bewertet daraus einen eigenen
Zwei-Schritt-Probezug mit seinen bisher gelernten Folgen. Wiederholtes Drehen
ohne Ortswechsel erhält einen Schleifenabzug. Gleichstände werden stabil aus
Situation und Aktionsname aufgelöst, nicht durch einen neuen Zufallswurf.
Treffen erlernte Vorhersage und beobachtete Folge zusammen, speichert ein
eigenes Vorhersage-Neuron diese Zuverlässigkeit; bei Abweichungen wird es
korrigiert. Wände oder Lava werden dabei nicht als fest einprogrammierte
Regeln bewertet – ihre Bedeutung entsteht weiterhin aus eigener Erfahrung.

Diese Schnittstelle heißt allgemein `action-cues`, `prospects` und
`action-feedback` und gehört nicht zu MiniGrid. Ein späterer Sprachadapter kann
über denselben Weg beispielsweise eine Handlung `write-word`, das angeforderte
Konzept und deren beobachteten Erfolg melden. Die Erfahrungslogik kennt weder
MiniGrid-Aktionsnamen noch eine feste Liste von Wörtern. Automatische
Retention-Folgen prüfen nach jedem Lauf ohne Nachlernen gleichmäßig verteilte
frühere Curriculum-Stufen; das Log fasst sie als `RETENTION-SUMMARY` zusammen.

Tür- und Extremtraining verwenden zusätzlich eine Fähigkeitsleiter für lange
Handlungsfolgen. Das NVB erhält keine vorgegebene vollständige Lösung. In den
ersten Motoriklektionen wird die Aktionsauswahl bewusst auf die gerade
unterrichtete Teilfähigkeit begrenzt; danach muss es dieselbe Aktion unter
allen Möglichkeiten selbst auswählen und die Teile durch eigene Erfahrungen
in die richtige Reihenfolge bringen. Dadurch bekommt es früher ein
überprüfbares Erfolgserlebnis:

1. Wand, Gegenstand, verschlossene Tür und Lava als verschiedene Folgen der
   eigenen Vorwärtsbewegung erfahren,
2. Wegdrehen und Umgehen zuerst in kleinen, eindeutigen Welten lernen,
3. in kleinen Räumen navigieren,
4. `pickup` zuerst isoliert ausführen und danach selbst unter allen Aktionen
   auswählen,
5. zu genau einem Objekt navigieren und anschließend zwischen zwei Objekten
   das verlangte auswählen (`Fetch`),
6. `toggle` mit getragenem Schlüssel zuerst isoliert ausführen und danach
   selbst auswählen,
7. den passenden Schlüssel in derselben `Unlock`-Aufgabe aufnehmen,
8. mit getragenem Schlüssel einen kurzen Weg zur Tür gehen und sie öffnen,
9. Schlüsselaufnahme, Weg und Öffnen zu einer vollständigen kurzen Kette
   verbinden,
10. Schlüssel und Tür selbst in einem zufälligen Raum finden (`Unlock`),
11. nach dem Öffnen ein weiteres Ziel erreichen (`DoorKey`) und die Kette auf
   größere Räume, Korridore und Hindernisse übertragen.

Die isolierten Lektionen enden genau beim erstmals erreichten Teilziel und
liefern dafür ein eigenes Umweltsignal. In den zusammengesetzten Stufen gibt
es dieses verkürzte Ende nicht mehr: Dort muss das NVB die zuvor gelernten
Teile selbst in der richtigen Reihenfolge verbinden.

Das Log nennt den jeweils trainierten Teil als `focus=...`. Erst drei Erfolge
in vier verschiedenen Welten schalten die nächste Teilfähigkeit frei. Damit
kann ein erfolgloses DoorKey-Verhalten nicht mehr direkt zwischen einfacher
Navigation und der vollständigen mehrstufigen Aufgabe pendeln.

Jede Trainingsfolge erhält einen neuen reproduzierbaren Seed und wechselt nach
einem festen Plan durch die verfügbaren Größen und Welttypen. Vorher- und
Nachherprüfung verwenden dagegen dieselben reservierten Welten. Dadurch misst
der Vergleich tatsächliche Veränderung am NVB, statt zwei zufällig
unterschiedliche Aufgaben miteinander zu vergleichen.

Der gleiche Test lässt sich ohne UI starten:

```bash
.venv/bin/python main.py benchmark \
  --suite variable-navigation \
  --episodes 40 --evaluations 6 \
  --state nvb_benchmark.nvb \
  --log nvb_benchmark.nvblog
```

Der entsprechende unbegrenzte CLI-Modus lautet:

```bash
.venv/bin/python main.py benchmark \
  --suite variable-navigation \
  --until-mastered \
  --state nvb_benchmark.nvb \
  --log nvb_benchmark.nvblog
```

Die menschenlesbare `.nvblog`-Datei enthält für jede Episode Umgebung, Seed,
Größe, Erfolg, Belohnung, Schrittzahl, Vorhersagefehler, Unsicherheit,
Exploration, Stillstand, neu gebildete Folgeverbindungen, dominante Handlung
und Abbruchgrund. Am Ende fasst sie Fortschritt oder Rückschritt sowie
Problemklassen zusammen, etwa `NO_GOAL_SIGNAL`, `STAGNATION`,
`ACTION_COLLAPSE`, `TOO_MANY_UNKNOWN_STATES`, `HIGH_UNCERTAINTY` und
`TIME_LIMIT`. Das Log ist bewusst kein Modellformat: Gelerntes bleibt im
binären, prüfsummengeschützten `.nvb`-Zustand; `.nvblog` dient ausschließlich
der für Menschen lesbaren Diagnose.

Die mitgelieferte Quelle zeigt das einfache Vorbereitungsformat:

```text
TEXT<TAB>Ein oder mehrere Sätze.
TASK<TAB>Auftrag<TAB>erwartetes Ergebnis
```

Das Ergebnisfeld ist keine globale Zielmatrix. Es ist eine zeitlich erlebte
Folge: Auftragsbegriffe aktivieren einen individuellen Auftragskern, danach
tritt die Ergebnis-Erfahrung auf. Verbindungen und Neuronen passen sich dabei
nur über ihre lokalen Zustände an.

Wichtig: Diese Stufe kann ähnliche Formulierungen gelernter Aufträge abrufen.
Explizite mehrstufige Aufträge kann sie inzwischen zerlegen und aus bekannten
Teillösungen zusammensetzen. Wiederholt bestätigte Beispiele können derzeit
Extraktion, Zeichenumkehr, Voranstellen, Anhängen, Präfix-/Suffixentfernung
sowie einige zweistellige Ganzzahloperationen als dauerhafte Prozedur bilden.
Sie kann jedoch noch keine beliebige neue Operation selbst erfinden, keine
verschachtelten Prozeduren aus Zwischenergebnissen planen und keine frei
formulierten Antworten erzeugen. Außerdem sind derzeit Auftragskerne
ausgelagert; Wort-, Sinnes- und Zeitfadenneuronen bilden weiterhin den ständig
aktiven Grundgraphen. Genau diese Grenzen werden in den Tests sichtbar
gehalten, statt sie als allgemeines Sprachverständnis auszugeben.

Die semantische Stufe versteht derzeit bewusst nur einen überprüfbaren
Teilbereich expliziter deutscher und englischer Satzmuster. Sie prüft eine
gelernte Behauptung noch nicht selbstständig auf Wahrheit und besitzt noch
keine frei gelernte vollständige Grammatik. Die Antwortinhalte stammen aus dem
Graphen; ihre gegenwärtigen deutschen Satzrahmen sind jedoch noch projektnativ
vorgegebene Realisierungsregeln.

## Erfahrungsgebundenes Wortlernen

Das NVB erhält keine Listen mit Übersetzungspaaren und keine Markierung
„Deutsch“ oder „Englisch“. Es verarbeitet rohe Sätze mit einem eigenen
Unicode-Tokenizer. Für jedes entdeckte Wort entsteht ein Neuron; zusätzliche
Sequenzneuronen speichern beobachtete Nachbarschaften.

Ein Teil der Äußerungen tritt zusammen mit neutralen Sinneskanälen wie `q01`
oder `q17` auf. Diese Bezeichner verraten dem System keine Bedeutung. Wenn etwa
zwei Wörter wiederholt mit demselben Sinnesmuster auftreten, können ihre
gelernten Profile ähnlich werden. Auf diese Weise kann das NVB Kandidaten wie
`cat <-> katze` entdecken, ohne dieses Paar direkt als Übersetzung erhalten zu
haben. Getrennte zusammenhängende Wortinseln im Sequenzgraph werden als
unbenannte Sprachgruppen gemeldet.

Das ist eine erste Form symbolischer Erdung, noch kein vollständiges
Sprachverständnis: Das System erkennt Erfahrungen und statistische
Zusammenhänge. Die Namen „Deutsch“ und „Englisch“ könnte es ohne eine spätere
äußere Benennung nur als Gruppe 1 und Gruppe 2 kennen.

Der Tokenizer in `nvb/language.py` ist vollständig projektnativ und verwendet
kein NLP-Paket. Er normalisiert Unicode-Schreibweisen, bewahrt Umlaute und `ß`,
erkennt kombinierte Akzente, vereinheitlicht typografische Apostrophe und trennt
Satzzeichen sowie Bindestrichkomposita deterministisch. Sein bewusst gesetzter
Geltungsbereich sind deutsche und englische Wortformen.

Das Sequenzexperiment präsentiert wiederholt `A -> B`. Danach wird in einem
frischen, ruhenden Graphen nur A als Hinweis gegeben. Ausgegeben werden das
Verbindungsgewicht und die dadurch ausgelöste B-Antwort jeweils vor und nach dem
Training. Der frische Prüfgraph verhindert, dass bloße Restaktivität als Lernen
gezählt wird.

Ein eigener Graph:

```python
from nvb import BrainConfig, NVBBrain

brain = NVBBrain(BrainConfig(seed=42))
brain.add_neuron("licht", labels={"sensor"})
brain.add_neuron("bewegung", labels={"sensor"})
brain.add_neuron("entscheidung", labels={"readout"})

brain.connect("licht", "entscheidung", weight=0.08, delay=1)
brain.connect("bewegung", "entscheidung", weight=0.08, delay=2)

for _ in range(1000):
    erfahrung = {"licht": 1.0, "bewegung": 0.4}
    report = brain.step(erfahrung)

print(brain.outputs("readout"))
brain.save("nvb_state.nvb")
```

## Eigene binäre Datenformate

Eine NVB-Datei beginnt mit der Kennung `NVBRAIN`, einer Haupt- und
Unterversion, der Nutzdatenlänge und einer Prüfsumme. Danach folgen klar
getrennte Binärblöcke:

```text
META  Laufzeit, Ereignis- und Geburtszähler
CONF  Architektur- und Plastizitätskonfiguration
NEUR  Neuronen, innere Zustände und Aktivitätsgedächtnisse
EXPR  Verdichtete Handlungsfolgen und lokales Erfahrungsvertrauen
CONN  Verbindungen, Gewichte, Eignungs- und Nutzungsspuren
EVNT  Noch nicht zugestellte verzögerte Signale
GROW  Erfahrungen für möglichen Strukturaufbau
RAND  Zufallszustand für exakt reproduzierbare Fortsetzung
```

Die Datei wird vor dem Laden vollständig auf Kennung, Version, Länge,
Prüfsumme, Blockstruktur und interne Referenzen geprüft. Sie ist damit nicht
nur eine Liste von Gewichten, sondern eine Momentaufnahme des lebenden
Neuronengraphen.

Daneben existieren zwei ebenfalls projektnative Formate:

- `.nvba`: vorbereitete Text- und Auftragserfahrungen, feste Indexeinträge,
  128-Bit-Begriffsspuren und Prüfsumme pro Materialkapsel. Die Ähnlichkeitssuche
  scannt den Index, hält nur die besten Treffer und lädt ausschließlich deren
  Nutzdaten.
- `.nvbt`: Archivfingerabdruck, nächste Position sowie Intervall-, Neu- und
  Erinnerungszähler mit Prüfsumme. Ein Cursor eines anderen Archivs wird
  abgewiesen.
- `.nvbp`: versionierte Neuronenseiten mit Generation, Begriffsspur und
  Prüfsumme. Neuere Generationen ersetzen ältere logisch; die Datei wird bei
  zu vielen überholten Generationen automatisch verdichtet.

JSON, Pickle, eine Datenbank oder ein fremder Vektorindex werden für keines
dieser Formate verwendet.

## Mathematischer Kern

Für Neuron \(i\) und Tick \(t\) ist der empfangene Gesamtwert \(x_i(t)\). Das
Neuron hält eine lokale Vorhersage \(p_i\) und bestimmt seine Überraschung

```text
e_i(t) = x_i(t) - p_i(t)
p_i(t+1) = p_i(t) + prediction_rate_i * e_i(t)
```

Sein Potential verbindet Leck, Eingang, Gedächtnisspur und Homöostase:

```text
u_i(t+1) = leak_i * u_i(t)
           + gain_i * (x_i(t) + bias_i)
           + memory_coupling_i * trace_i(t)
           - adaptation_coupling_i * adaptation_i(t)
```

Die eigene beschränkte Reaktionsfunktion ist

```text
a_i = u_i / (1 + curvature_i * abs(u_i))
```

Eine Verbindung \(i -> j\) pflegt eine abklingende Eignungsspur

```text
eligibility_ij = 0.9 * eligibility_ij + trace_i * surprise_j
weight_ij += learning_rate_ij * eligibility_ij - decay * weight_ij
```

Das ist eine bewusst einfache erste lokale Hypothese. Sie ist nicht als
endgültiges Lernprinzip gesetzt, sondern als austauschbare, messbare Basis.

## Entwicklungsrichtung

Die nächsten sinnvollen Stufen sind: echte Zerlegung mehrstufiger Aufträge,
erlernbare Erfolgs- und Fehlschlagssignale aus einer Umwelt, konkurrierende
Lösungswege, episodische Konsolidierung, gezieltes Vergessen sowie Benchmarks
für Transfer auf Aufgaben, deren Ergebnis nicht bereits im Archiv steht. Jede
Erweiterung muss gegen eine feste Baseline getestet und als Zustandsübergang
speicherbar bleiben.
