# QUITUS / QUVRAX — ancre publique (2026-12-12)

Ancre signee des journaux QUITUS/QUVRAX, publiee hors bande selon le lot
signe par le fondateur le 2026-12-12 (options A + B : OpenTimestamps +
GitHub public). Empreintes seulement, aucune donnee personnelle.
Encaisse prouve a cette date : 0 EUR.

Fichiers :
- `ANCRE-QUITUS.txt` : le texte ancre (octets exacts signes).
- `ANCRE-QUITUS.signature.hex` : signature Ed25519 (hex) des octets exacts.
- `quvrax-cle-publique.pem` : cle publique Ed25519.
- `ANCRE-QUITUS.txt.ots.b64` : preuve OpenTimestamps (base64 ; decoder pour
  obtenir le fichier .ots, calendriers alice + bob, ancrage Bitcoin en attente
  au moment de la publication, `ots upgrade` plus tard).

Verification par un tiers, sans nous croire :
1. Decoder la signature hex en binaire (64 octets) -> ANCRE-QUITUS.txt.sig
2. `openssl pkeyutl -verify -pubin -inkey quvrax-cle-publique.pem -rawin -in ANCRE-QUITUS.txt -sigfile ANCRE-QUITUS.txt.sig`
3. `ots verify ANCRE-QUITUS.txt.ots` (avec ANCRE-QUITUS.txt a cote)

Ce que ca prouve : a cette date, les journaux ancres avaient au moins ce
nombre d'entrees et ces empreintes ; toute troncature ou reecriture du
prefixe ancre devient detectable.
Ce que ca ne prouve pas : que le contenu des entrees est vrai, ni aucun
argent. L'argent reste compte encaisse net a J+45.

Rotation/revocation : nouvelle cle publiee ici, signee par l'ancienne ;
revocation annoncee ici et horodatee. Les signatures anterieures a une
revocation restent verifiables, celles posterieures ne valent rien.
