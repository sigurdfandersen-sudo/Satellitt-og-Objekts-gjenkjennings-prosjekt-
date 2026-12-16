# Tre skipsdetektorer på HRSID — plan og prosjektavtale

**Status: forslag til godkjenning.** Dette dokumentet beskriver den nye, tredelte prosjektideen. [AGENTS.md](AGENTS.md) gjelder fortsatt. [PLAN.md](PLAN.md), [OPPSTART.md](OPPSTART.md) og [DATAFORDELING.txt](DATAFORDELING.txt) gir historikk, men beskriver delvis en eldre plan og status. Ikke endre modellkode ut fra dette forslaget alene.

## Mål og avgrensning

Alle tre spor skal løse **samme oppgave**: få ett SAR-bilde fra HRSID og returnere null, én eller flere skipsbokser med en skår. Hovedleveransen er en etterprøvbar sammenligning, ikke nødvendigvis tre modeller med høy presisjon. SAR-bildene viser radarrefleksjoner. Resultater på HRSID dokumenterer ikke ytelse på bilder fra Mattias sitt antenne- og mottaksspor.

| Spor | Ansvar for kode | Forventet modell | Arbeidsmappe / gren |
|---|---|---|---|
| Egen kode | Sigurd. Læremester gir spørsmål og hint, uten å skrive implementasjonen. | En enkel detektor Sigurd kan forklare. Modellvalget er hans. En ren skip/bakgrunn-klassifikator kan være en øvelse, men teller ikke i bokssammenligningen. | Hovedmappen `Satellitt-og-Objekts-gjenkjennings-prosjekt-` / `main` |
| Lokal KI | Qwen 4. Loggfør eksakt modell-ID, oppgave, bibliotekbruk og manuelle rettelser. | Egenbygd, Faster R-CNN-inspirert detektor: finn mulige områder, og vurder og juster boksene i neste trinn. Ikke bruk en ferdig bibliotekmodell. | `Satellitt-Qwen` / `qwen-rcnn` |
| OpenAI-spor | Codex er foreslått som kodeagent, kun på uttrykkelig bestilling. Noter eksakt modell-ID, om Codex kjøres direkte eller via Hermes, og manuelle rettelser. Byggeagent kan koordinere uten å blande inn annen modellkode. | En egenbygd YOLO-inspirert detektor i PyTorch, ikke bare et kall til `YOLO(...).train()`. Dokumenter hva som er implementert selv. | `Satellitt-Hermes` / `hermes-bygger` |

Tidligere Ultralytics-resultater under `runs/detect/`, inkludert `train-6`, kan omtales som en separat referanse. De skal ikke telles som Codex-sporets egen løsning. De loggførte valideringsresultatene er ikke en testmåling.

## Felles data og grensesnitt

1. Behold HRSID-originalene i hovedmappen under `data/raw/HRSID_JPG/`. Bruk én felles datarot som parameter eller lokal innstilling; ikke kopier datasettet til hvert worktree. Rådata skal ikke endres.
2. Lås den **eksisterende** fordelingen: trening 3 880 bilder fra 96 kilde-ID-er, validering 741 fra 20, test 983 fra 21. Kilde-ID er prefikset før første understrek, for eksempel `P0001`. Ingen kilde-ID eller bildefil kan forekomme i mer enn én gruppe. Dette er ikke det samme som å ha verifisert geografisk uavhengighet.
3. Foreslått neste endring: legg de verifiserte bildelistene i `data/splits/` etter avklaring av hva som kan versjoneres eller publiseres. Inntil da er de lokale listene i `data/raw/bildelister/` referansen. Registrer versjon eller kontrollsummer for listene, og behold koblingen mellom filnavn og COCO-`image_id`.
4. Én fasit, ulike interne representasjoner: HRSID er kilden til bokser og klasse. Modellene kan bruke ulike tensorformer, bildebehandling og interne klasse-ID-er, men det skal dokumenteres. Ingen spor får ekstra treningsbilder uten at dette avtales som et eget forsøk.
5. Foreslått felles prediksjonsformat: én JSON-post per funn med `image_id`, `bbox` som `[x_min, y_min, bredde, høyde]` i originale bildepiksler, `score` og klasse `ship`. Lever også listen over alle behandlede bilde-ID-er, slik at evaluator kan skille «ingen funn» fra «bildet ble aldri kjørt». Bruk bare én evaluator og én definisjon av klassen.

## Regler for en rettferdig sammenligning

- **Data:** Trening lærer modellvekter. Validering brukes til modellvalg og terskler. Test holdes utenfor modellutvikling og kjøres når modeller og innstillinger er låst. Rådata kan være teknisk tilgjengelige; det er en arbeidsavtale, ikke en tilgangssperre.
- **Startvekter:** Alle tre detektorer bygges fra bunnen av og trenes med nyinitialiserte vekter. Ingen ferdigtrente delnettverk eller vekter fra tidligere forsøk. Innen hvert spor er det lov å gjenoppta egen trening; loggfør i så fall hvilken kjøring vektene kommer fra.
- **Budsjett:** Avtal omfang og et felles tak på GPU-tid før agentene starter. Loggfør faktisk tid, maskinvare, seed, batchstørrelse, bildeoppløsning og treningsinnstillinger. Avtal hva som kan avvike og hvorfor.

### Hva «fra bunnen av» betyr for alle tre spor

- **Tillatt:** Grunnkomponenter som PyTorch-tensorer, `nn.Conv2d`, aktiveringer, optimerere, automatisk derivasjon, grunnleggende tapsfunksjoner og `DataLoader`. Pillow kan lese bilder. Ingen trenger å skrive om PyTorch, bildeavkoding eller den felles evaluatoren.
- **Bygg selv i hvert spor:** Sett sammen eget delnettverk som trekker ut bildemønstre, egne lag som gir bokser og skårer, egen logikk for å koble modellens forslag til fasit, egen sammensetning av tapene, og egen trenings- og prediksjonsløkke. Qwen-sporet bygger selv opplegget for å foreslå områder og vurdere dem i to trinn. ChatGPT-sporet bygger selv opplegget for direkte boks- og skårprediksjon.
- **Ikke tillatt:** Ferdige detektorer, ferdige delnettverk for bildeanalyse, ferdige deteksjonshoder eller komplette treningssystemer. Det omfatter eksempelvis Ultralytics `YOLO(...)`, `torchvision.models.detection.fasterrcnn_*` og importerte modellimplementasjoner. Å velge `weights=None` gjør ikke en ferdigimportert arkitektur egenbygd.
- **Kilder:** Qwen og ChatGPT kan lese dokumentasjon, fagartikler og forklaringer på nettet og bruke ideene som inspirasjon. Oppgi hvilke kilder som påvirket designet. Ikke kopier eller importer ferdige detektorer, treningsløkker eller hele implementasjoner. Egne løsninger trenger ikke være identiske med forskningsmodellene; kall dem Faster R-CNN-inspirert og YOLO-inspirert hvis de er forenklet.
- **Gråsoner:** Forslag til felles regel: små operatorer for boksgeometri eller pooling kan tillates hvis de ikke utgjør et helt modelltrinn og føres opp for alle spor. Avklar konkret før bruk, for eksempel for RoI Align eller NMS. Regelen om ingen ferdige modeller og ingen ferdigtrente vekter gjelder uansett.

### Måling, forfatterskap og samarbeid
- **Måltall:** Bruk `mAP50–95` som hovedmål for hvor godt boksene finnes og plasseres; rapporter også `mAP50`, precision, recall, treningstid og gjerne prediksjonstid målt på samme maskin. Precision og recall avhenger av skårterskelen. Bestem en felles regel for å velge terskel på validering, og dokumenter den før test. Bruk samme evaluator, testliste og regler for alle.
- **Tolkning:** Sammenlign løsningene, ikke kodeforfatterne alene. Når arkitektur, bibliotek og kodeforfatter varierer samtidig, kan ikke et resultat isolere effekten av hvem som skrev koden. En egen forfattertest ville kreve samme modelloppgave og mest mulig like rammer.
- **Forfatterskap:** Felles datasplitt, format og evaluator føres separat fra modellkoden, med opphav dokumentert. Ikke gi sporene hverandres implementasjon som startpunkt. Sigurd registrerer egen kode, eventuelle hint, agentgenererte endringer og manuell etterredigering. Dokumenter avvik framfor å skjule dem.
- **Skrivetilgang:** Hver implementerende agent får eksplisitt mappe og oppgave. Læremester endrer ikke prosjektfiler som standard. Ingen retter andres spor, installerer pakker, kjører lang trening, publiserer eller pusher uten godkjenning. Worktree skiller arbeidsmapper, men hindrer ikke en agent teknisk fra å lese eller skrive i andre mapper.
- **Felles endringer:** Legg felles dokumentasjon og grensesnitt i egne commits, atskilt fra modellkode. Del bare de avtalte felles commitene med de andre grenene. Ikke slå sammen hele modellgrenene mens forsøkene pågår. Noter commit-ID, dataversjon og resultatmappe for hvert forsøk.

## Arbeidsplan og ferdigkriterier

| Trinn | Arbeid | Ferdig når |
|---|---|---|
| 1. Lås oppgaven | Godkjenn avtalen, skill prosjektkode fra felles infrastruktur, og avklar startvekter, bibliotekbruk og ressursbudsjett. Gjør bildelistene felles og versjonerte. | Alle får samme oppgaveark, datalister og måleregler. Ingen lokale kildefiler overskrives. |
| 2. Bygg og test den felles kontrakten | Les ett bilde med fasit fra samme datarot i alle worktrees. Prøv evaluator på en liten fast fasit med eksempel på treff, bom og tom prediksjon. | Samme bilde-ID og koordinater oppfattes likt i alle spor. Evaluatoren skiller treff, feil og ingen boks. |
| 3. Bygg modellene uavhengig | Start med ett bilde, så én liten batch og deretter én kort teknisk trening. Skriv resultater i en egen mappe per spor. | Alle tre kan lese felles data, produsere gyldige bokser og levere prediksjoner til samme evaluator. |
| 4. Kjør valideringsforsøk | Tren innenfor budsjettet. Velg modellversjon og skårterskel etter forhåndsavtalt regel. Noter commit, data, miljø og innstillinger. | Tre låste modeller eller en presis forklaring på hvorfor et spor ikke kom i mål. |
| 5. Evaluer og skriv rapport | Kjør de låste modellene på felles testliste. Sammenlign tall og vis eksempler på treff, falske funn og oversette skip. Vurder publiseringsvilkår for bilder og vekter. | Sammenligningstabell, dokumentert fremgangsmåte, feilanalyse og tydelige begrensninger. |

## Verifisert status før første felles oppgave

- De tre worktrees er registrert på riktige grener og deler samme Git-repo. Alle startet fra `18dcf36`. Hovedmappen har en lokal endring i `src/cnn2.py`; de to agentmappene er rene før dette dokumentutkastet.
- De lokale listene stemmer med bildene i de tre bearbeidede gruppene. Til sammen dekker de den samlede COCO-fasiten. Ingen felles kilde-ID-er eller bildefiler ble funnet mellom gruppene. Bare `.gitkeep` er sporet i `data/splits/`.
- `.venv`, HRSID-data og vekter finnes i hovedmappen, men ikke i agentmappene. `hrsid.yaml` peker allerede til hovedmappens bearbeidede data via absolutt sti. Skript som åpner relative `data/...`- eller `models/...`-stier kan likevel ikke kjøres fra agentmappene som de står nå. Det er ikke etablert en felles, testet data- og kjørekontrakt ennå.
- En skrivebeskyttet prøve med hovedmappens Python-miljø og en eksplisitt felles datarot dekodet samme JPEG fra alle tre arbeidsmapper. Alle fikk bilde-ID `39`, størrelse `800 × 800` og tre COCO-bokser. Dette verifiserer at den delte tilgangen fungerer på maskinen, ikke at modellskriptene bruker den.
- Syntakskontroll uten å kjøre skriptene: alle seks Python-filer i hovedmappen kunne tolkes. Den inncommittede `src/cnn2.py` i begge agentmappene gir `IndentationError: unexpected indent` på linje 101. Dette er forskjellig fra den lokale utgaven i hovedmappen. Den lokale utgaven er ikke kjørt som del av kontrollen, og syntakskontroll bekrefter ikke at den fungerer under kjøring.

**Første praktiske oppgave etter godkjenning:** gjør den bekreftede lesetesten gjentakbar med en felles datarot og versjonerte bildelister, slik at alle tre spor kan kjøre samme kontroll uten hardkodet lokal sti. Ikke start ny trening for å teste mappestrukturen.
