Logboek casus C

### 26 november 2026 Nicole
Opdracht gelezen en bestandjes aangemaakt.

### 30 november 2026 Nicole

Vandaag heb ik de casusbeschrijving en de bestaande code in `nlp.py` en `tokenize.py` doorgenomen. Ik heb de methode `decode` toegevoegd aan `BPETokenizer`. Deze zet token-ID's terug om naar tekst door elk ID op te zoeken in het vocabulaire en de einde-woord-markering te vervangen door een spatie. Daarnaast heb ik `encode` aangepast, zodat de tokens als getallen worden teruggegeven zoals de casus vraagt. Omdat de Engelse tekst tekens bevat die niet in de Nederlandse tekst voorkomen, heb ik een `<unk>`-token aan het vocabulaire toegevoegd. Ook heb ik `write_tokens` aangepast, zodat de getallen goed worden weggeschreven.

Daarna heb ik op de Nederlandse en de Engelse Wikipedia-tekst over kanker elk een encoding van 1000 tokens getraind. Ik heb de Engelse tekst met de Nederlandse encoding omgezet naar tokens en weer teruggezet naar tekst, en dat werkte. De volgende keer maak ik de vier tokenbestanden en begin ik aan het notebook voor les 1.