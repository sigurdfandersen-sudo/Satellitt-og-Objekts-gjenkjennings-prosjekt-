# Overlevering – tre skipsdetektorer på HRSID

**Start her i en ny chat.** [PLAN-OG-PROSJEKTAVTALE.md](PLAN-OG-PROSJEKTAVTALE.md) har prosjektreglene, arbeidsplanen og ferdigkriteriene. [AGENTS.md](AGENTS.md) gjelder for arbeidsmåten: Sigurd eier læringskoden. De eldre `PLAN.md`, `OPPSTART.md` og `DATAFORDELING.txt` er historikk og er ikke fullstendig oppdatert. Denne filen er en oppsummering av sist bekreftet tilstand; sjekk Git før arbeid.

## Det som er avklart

- Tre uavhengige modeller på samme oppgave: ett HRSID-radarbilde inn, null eller flere skipsbokser med skår ut. Sigurd skriver sin egen detektor; Læremester forklarer og gir hint uten å skrive den. Lokal Qwen 4 lager en Faster R-CNN-inspirert totrinnsdetektor i `Satellitt-Qwen`. OpenAI Codex er det foreslåtte verktøyet for det andre KI-sporet og lager en YOLO-inspirert detektor i `Satellitt-Hermes`. Velg og noter eksakt Codex-modell og om den kjøres direkte eller gjennom Hermes. Byggeagent kan koordinere uten å være en ekstra kodeforfatter i modellsporet.
- Alle bygger modell og treningsløkke fra grunnen av med nyinitialiserte vekter. Vanlige PyTorch-komponenter er tillatt; ferdige detektorer, ferdige bildedeler, ferdigtrente vekter og komplett kopiert modell-/treningskode er ikke det. Dokumentasjon og fagartikler kan brukes som inspirasjon; oppgi kilder og nøyaktig agentmodell. Hold felles infrastruktur og hvem som skrev den separat fra modellsporene.
- Samme datadeling, boksfasit og evaluator. Validering til modellvalg og terskler; ikke bruk test til utvikling. Hovedmål er mAP50–95, med mAP50, precision, recall og kjøretid som tillegg. Gamle Ultralytics-logger (`runs/detect/train-6/`) er en separat valideringsreferanse, ikke et resultat fra det tredelte forsøket. Mattias sitt antennespor er separat.
- Ikke avklart: om små operatorer som NMS/RoI Align tillates, felles treningsbudsjett og hvilken egen detektor Sigurd velger. Disse valgene blokkerer ikke den første felles lesetesten.

## Arbeidsmapper og verifisert status

Alle tre ligger under `D:/koding/Svalbard prosjekter/` og delte Git-commit `18dcf36` ved siste kontroll:

| Mappe | Gren | Eier av modellarbeidet |
|---|---|---|
| `Satellitt-og-Objekts-gjenkjennings-prosjekt-` (bindestrek til slutt) | `main` | Sigurd / Læremester som veileder |
| `Satellitt-Hermes` | `hermes-bygger` | OpenAI Codex (foreslått) |
| `Satellitt-Qwen` | `qwen-rcnn` | Lokal Qwen 4 |

- **Ikke overskriv `src/cnn2.py` i hovedmappen.** Den har Sigurds ucommittede endringer. Agentgrenene har den inncommittede utgaven med `IndentationError` på linje 101. Det siste er bekreftet ved syntakskontroll, ikke modellkjøring. Ikke kopier den lokale læringskoden inn i agentgrenene bare for å passere kontrollen.
- **Plan og overlevering finnes foreløpig bare lokalt i hovedmappen.** Les dem via absolutt sti fra agentmappene inntil felles dokumentasjon eventuelt deles i egne commits. Ingen push eller treningsjobb er bestilt.
- Rådata, `.venv` (Python 3.13.13), vekter og gamle kjøringer ligger i hovedmappen. `hrsid.yaml` peker mot hovedmappens bearbeidede data, men flere skript har relative stier. Ikke kopier datasettet, og ikke anta at skriptene virker fra en agentmappe uten en eksplisitt datasti.
- Lokale lister under `data/raw/bildelister/` er fasit for fordelingen nå: trening **3 880** bilder / **96** kilde-ID-er, validering **741 / 20**, test **983 / 21**. Listene stemmer med de bearbeidede mappene og samlet COCO-fasit; ingen filnavn eller kilde-ID-er overlapper. `data/splits/` inneholder bare en sporet `.gitkeep`. Behold den eksisterende fordelingen; ikke trekk nye grupper.
- Bekreftet lesetest fra alle tre arbeidsmapper: med hovedmappens Python og eksplisitt datarot ble `P0001_3600_4400_4200_5000.jpg` dekodet som `800 × 800`, COCO-bilde-ID `39`, med tre fasitbokser. Første boks var `[282, 222, 62, 19]` i COCOs pikselformat `[x_min, y_min, bredde, høyde]`. Testen startet ingen modell. Den bekrefter datatilgang, ikke en ferdig kjørekontrakt i prosjektet.

## Oppstartsprompter for nye chatter

**Til lokal Qwen 4 — åpne `D:/koding/Svalbard prosjekter/Satellitt-Qwen` (`qwen-rcnn`):**

> Start Qwen-sporet for skipsdeteksjon. Les `AGENTS.md`, `OVERLEVERING.md` og `PLAN-OG-PROSJEKTAVTALE.md` fra `D:/koding/Svalbard prosjekter/Satellitt-og-Objekts-gjenkjennings-prosjekt-`. Skriv bare i `Satellitt-Qwen`. Du skal bygge en egen Faster R-CNN-inspirert totrinnsdetektor i PyTorch fra bunnen av, uten ferdige modeller eller ferdigtrente vekter. Dokumentasjon og fagartikler er tillatt; loggfør modell-ID, kilder og eventuelle avvik. Første oppgave er å verifisere at du kan lese ett felles trenings- eller valideringsbilde med COCO-fasit ved hjelp av en eksplisitt datarot. Når den felles datakontrollen finnes, bruk den framfor å lage en ny variant. Ikke endre delingen, bruk testsettet, les Codex sin modellkode eller start trening ennå. Rapporter faktiske resultater og eventuelle blokkeringer. Ikke installer pakker, push eller rør andre arbeidsmapper.

**Til OpenAI Codex — åpne `D:/koding/Svalbard prosjekter/Satellitt-Hermes` (`hermes-bygger`):**

> Start Codex-sporet for skipsdeteksjon. Les `AGENTS.md`, `OVERLEVERING.md` og `PLAN-OG-PROSJEKTAVTALE.md` fra `D:/koding/Svalbard prosjekter/Satellitt-og-Objekts-gjenkjennings-prosjekt-`. Skriv bare i `Satellitt-Hermes`. Du skal bygge en egen YOLO-inspirert detektor i PyTorch fra bunnen av, uten ferdige modeller eller ferdigtrente vekter. Dokumentasjon og fagartikler er tillatt; loggfør eksakt Codex-modell, kilder og eventuelle avvik. Første oppgave er å verifisere at du kan lese ett felles trenings- eller valideringsbilde med COCO-fasit ved hjelp av en eksplisitt datarot. Når den felles datakontrollen finnes, bruk den framfor å lage en ny variant. Ikke endre delingen, bruk testsettet, les Qwen sin modellkode eller start trening ennå. Rapporter faktiske resultater og eventuelle blokkeringer. Ikke installer pakker, push eller rør andre arbeidsmapper.

## Første anbefalte byggeoppgave for felles infrastruktur

Gjør lesetesten til en liten, gjentakbar **felles datakontroll**. La den ta en eksplisitt datarot og lese én eksisterende trenings- eller valideringsoppføring og tilhørende COCO-fasit, uten å importere eller kjøre eldre modellskript. Verifiser fra alle tre worktrees at det samme bildet og de samme boksene kommer ut. En naturlig oppfølging er å låse bildelistene under `data/splits/` etter godkjenning, og deretter definere og teste den felles evaluatoren. Ikke tren modeller, installer pakker, kopier datasett eller rør `src/cnn2.py` i denne oppgaven.
