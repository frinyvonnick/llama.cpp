# UPSTREAM — ce que le fork Snotra ajoute au llama.cpp d'Unsloth

Ce fichier est la seule liste des ajouts de la branche `snotra` du fork
`frinyvonnick/llama.cpp`, fork de [unslothai/llama.cpp](https://github.com/unslothai/llama.cpp).
Il dit d'où la branche part, quels commits elle ajoute, et ce que chaque ajout change, vu de
l'extérieur, avec le test qui le prouve. La raison de chaque changement est dans son message de
commit ; ce fichier ne la répète pas.

Aucun contrôle automatique ne le tient encore à jour (le fork LibreChat a le sien ; à écrire ici).

## 1. D'où on est parti

Le binaire d'Unsloth n'est pas sa branche `master`. C'est une étiquette de llama.cpp amont
(ggml-org) sur laquelle Unsloth fusionne une liste de PR « épinglées » chacune à un commit
précis : `scripts/unsloth/pr-set.json`, lu dans une étiquette `bNNNNN-mix-xxxxxxx` du dépôt
Unsloth. Le `master` d'Unsloth ne porte que cet outillage et la liste.

- Étiquette amont : `b12966` (ggml-org), commit `9a811bab3c4242226acfcdff4b75e64d590a1e0f`.
- Liste d'épingles : étiquette Unsloth `b12966-mix-e49c75f`, commit
  `1ab70f090938648254ce510485f2ba1242ad6707` : 49 épingles, toutes des PR d'unslothai.
- Le mix : `ba30496c9`, dernier des 49 commits « Merge unslothai/llama.cpp#N @ sha » rejoués
  par [`snotra/mix.sh`](snotra/mix.sh) (`snotra/mix.sh b12966 b12966-mix-e49c75f <branche>`).

Pourquoi cette base. Le binaire Qwen4 en service vient de `/home/snotra/llama-qwen4-pause-tree`
puis `/home/snotra/llama-qwen4-mtp-tree`, copies de `/home/claude/llama-qwen4-mix/tree` au commit
`0ea66d1da` (build `b13533-0ea66d1da`). Ce commit est un mix local, absent de GitHub, construit
le 04/12 par `/home/claude/llama-qwen4-mix/mix.sh` avec la base et la liste ci-dessus. Le mix
rejoué ici a le même arbre, à l'octet près : `git rev-parse ba30496c9^{tree}` et
`git rev-parse 0ea66d1da^{tree}` rendent tous deux `b933c3f1e1fd97b6bcffd4ef5ae99b6e313ab243`
(relevé le 22/12), et `git rev-list --count` donne 13533, le numéro de build en service.
L'autre clone lisible, `/home/claude/llama-qwen4` au commit `4f633de` (`master` d'Unsloth du
03/12), n'a servi qu'à fournir l'outillage : ce n'est pas l'arbre d'un binaire.

### Remonter vers un nouveau mix d'Unsloth

1. Récupérer les étiquettes : `git fetch unsloth --tags` ; prendre la plus récente
   `bNNNNN-mix-xxxxxxx` (au 22/12 : `b13171-mix-036ab38`, 234 épingles).
2. Rejouer le mix sur une branche neuve :
   `snotra/mix.sh bNNNNN bNNNNN-mix-xxxxxxx mix/bNNNNN-mix-xxxxxxx`. Un conflit arrête le script
   et nomme l'épingle : c'est Unsloth qui doit la réépingler, on ne la corrige pas ici.
3. Une branche de travail partie du mix : `git cherry-pick` des commits de la section 2, un par
   un, dans l'ordre. Un patch déjà présent dans la nouvelle base (amont ou épingle Unsloth)
   ne se reprend pas : le noter dans sa fiche, section 3, avec le commit qui le porte.
   Un patch qui ne s'applique plus se refait de zéro contre ses scénarios de la section 3.
4. Dans ce fichier : étiquette amont, liste d'épingles, mix et liste des commits, dans un commit
   qui ne touche que `UPSTREAM.md`.
5. [`snotra/build.sh`](snotra/build.sh), puis les tests cités par la section 3.
6. La branche devient `snotra` par un push d'Yvonnick ; l'ancienne `snotra` reste lisible sous
   une étiquette `snotra-bNNNNN` (un mix change tous les hash : la branche ne se fusionne pas,
   elle se refait).

Au 22/12, sur `b13171-mix-036ab38` : unslothai#781 s'applique tel quel ; unslothai#704 entre en
conflit dans la boucle qui remplit le lot de prompt (épingle `LLAMA_SERVER_CKPT_TAIL_FUSE`) ; le
correctif de ggml-org#34362 ne s'applique qu'avec décalage (`patch -F3` : 2 morceaux sur 2).
ggml-org#34964 et #33562 ne sont ni dans `b13171` ni dans la liste d'épingles : ils restent à porter.

### Ajouter un patch

Le commit du patch d'abord, son message cite sa source (PR, commit, ou « local »). Puis un commit
qui ne touche que `UPSTREAM.md` : sa ligne dans la liste et sa fiche. Un correctif écrit par
Unsloth pour sa base (une PR unslothai) se préfère à la PR amont du même effet : il vise la même
étiquette et se porte comme une épingle de plus.

## 2. Les commits ajoutés

Les commits de `ba30496c9..snotra`, du plus ancien au plus récent, hors commits qui ne touchent
que `UPSTREAM.md`.

- `b7a970dce` build : Unsloth fingerprint in build-info.cmake (post.sh of the mix)
- `daf2a5ae1` llama : size the k-pool reserve of a unified KV cache by its stream count (ggml-org#34964)
- `56fcff1e6` server : pause and recompute a request when the unified KV cache is full (ggml-org#33562)
- `c24e99f27` model : --mtp-device places the built-in MTP draft block on its own device (Snotra, local)
- `d7912dfcb` snotra : tools of the fork (mix of the Unsloth pr-set, build, #33562 resolution)
- `34dec2d27` server : cap the prompt tokens of a step that also decodes (LLAMA_SERVER_PREFILL_BUSY_MAX=N) (unslothai#704)
- `bb013e500` server : add pending prompts to the batch smallest remaining prompt first (ggml-org#34362 comment)
- `9bd6a4d07` server : keep a hybrid slot prompt in the prompt cache across an interleaved request (LLAMA_SERVER_CACHE_HYBRID_KEEP=1) (unslothai#781)
- `722525926` server : prompt cache on disk, --cache-disk (ggml-org#32303)
- `9c9140e85` tests : space the saves of the shared disk cache case (coarse file times)
- `0b8f085ed` server : keep the checkpoint at the end of the system prompt, log the prompt reuse in numbers (Snotra, local)
- `c8c5ee0de` snotra : build.sh compiles test-server-prompt-cache
- `100aeec82` server : copy a partly reused prompt cache entry instead of moving it out (Snotra, local)
- `cb10a6f3e` server : a partly reused cache entry stays only below keep_partial_max, never when read from disk (Snotra, local)
- `9f91b4dec` server : réserver les dernières places aux requêtes qui les visent par id_slot, --slots-reserved (Snotra, local)
- `dee5834af` server : borner n_cmpl et les groupes de /decision aux places non réservées (Snotra, local)

`c2fd3d9eb` (tout jusqu'à `c8c5ee0de`) est en service sur Qwen4 depuis le 23/12 à 11:09
(`b13550-c2fd3d9eb`). `100aeec82` et `cb10a6f3e` ne sont pas posés. `9f91b4dec` et `dee5834af`
(branche `place-juge`, 31/12) ne sont pas posés ; leur pose emporte aussi `100aeec82` et
`cb10a6f3e`.

## 3. Les patchs

### Empreinte « Compiled by the Unsloth team » — `b7a970dce`

- Source : étape `post.sh` du mix (`/home/claude/llama-qwen4-mix/post.sh`), qui modifie
  `cmake/build-info.cmake` sans commit. L'étape `reconcile_op_count.py` ne change rien sur ce mix.
- En service : oui, la chaîne est dans `libllama-common.so` des binaires `llama-qwen4-pause` et
  `llama-qwen4-mtp` (relevé le 22/12).

#### Scénario : la build se reconnaît comme une build Unsloth

- Étant donné une build de `snotra`
- Quand on lit `llama-server --version`
- Alors la cible se termine par « (Compiled by the Unsloth team) »

Test : `strings build/bin/libllama-common.so | grep "Compiled by the Unsloth team"`.

### La réserve de l'indexeur comptée une fois — `daf2a5ae1`

- Source : [ggml-org#34964](https://github.com/ggml-org/llama.cpp/pull/34964), commit de fusion
  `0c4e8c850d34eaa7e6db4760ed764a3ade667f28`, porté sur ce mix le 17/12 (décalages de lignes
  seulement).
- Amont : fusionnée le 17/12/2026 (vérifié par `gh pr view` le 22/12). Pas dans `b13171`.
- Unsloth : absente de la liste d'épingles de `master` et de `b13171-mix-036ab38` (22/12).
- En service : oui, commit local `b146e00` de l'arbre en service. Contenu égal à ce portage :
  supposé, non vérifié (l'arbre est illisible pour le compte `claude`).

#### Scénario : plus de places ne grossit plus la réserve

- Étant donné Qwen4 avec `--kv-unified` et 8 places
- Quand le serveur démarre
- Alors le tampon de calcul de la carte 0 au journal compte la remise en commun des clés de
  l'indexeur une seule fois (655 + 0,5 × lot Mio), non une fois par place

Test : `tests/llama-context/cases-rs.cpp` (cas modifiés par la PR) ; relevés du 17/12 dans le
journal `docs/journal/2026-12-17-banc-cache-kv.md` du dépôt Snotra.

### Pause et recalcul quand l'enveloppe est pleine — `56fcff1e6`

- Source : [ggml-org#33562](https://github.com/ggml-org/llama.cpp/pull/33562), commit de fusion
  `a537382b2dbc91d3b8bb15c33c0b0b813299b0e0`, cherry-pick avec la résolution du 20/12 rejouée
  par [`snotra/resoudre-33562.py`](snotra/resoudre-33562.py) : le mécanisme « donor » amont et
  les tests amont absents de cette base sont écartés ; une ligne ajoutée, `n_media()`.
- Amont : fusionnée le 18/12/2026 (vérifié par `gh pr view` le 22/12). Pas dans `b13171`.
- Unsloth : absente de la liste d'épingles de `master` et de `b13171-mix-036ab38` (22/12).
- En service : oui (`--kv-unified-preempt` et `kv_preemptions_total` dans les bibliothèques
  servies, relevé le 22/12). Égalité avec l'arbre servi : `common/arg.cpp` et
  `common/common.h` ont les blobs `a019d10` et `1bd4cb3` que cite le `git diff` de l'arbre mtp
  du 21/12 ; même résultat de tests que la build du 20/12 (67 tests, 310 assertions). Le reste
  n'est pas vérifié : 620 lignes ajoutées ici contre 621 relevées le 20/12, une ligne d'écart
  non localisée.

#### Scénario : une enveloppe pleine ne coupe plus toutes les places

- Étant donné `--kv-unified` et des requêtes qui remplissent l'enveloppe partagée
- Quand une place ne trouve plus de cellule
- Alors la requête la plus récente est mise en pause puis recalculée, aucune requête ne reçoit
  « Context size has been exceeded », et `/metrics` compte `kv_preemptions_total`

Test : `test-server-component` (`server_slot_sched_paused`, `server_queue_deferred_order`) ;
`tools/server/tests/unit/test_kv_preempt.py` ; `llama-server --help | grep kv-unified-preempt`.

### Le brouillon MTP sur sa propre carte — `c24e99f27`

- Source : patch local du 21/12 (`/home/snotra/llama-qwen4-mtp-tree`, non commité là-bas). Diff
  repris du rendu de ce chantier, test repris de son étape 2.
- Amont et Unsloth : rien d'équivalent (recherche `gh` du 22/12 ; unslothai#614 et #674 touchent
  le MTP sans placer le bloc).
- En service : oui, `--mtp-device CUDA1` depuis le 21/12 à 12:03. Égalité avec l'arbre servi :
  les cinq fichiers de code ont les blobs que cite son `git diff` (`fddb70f`, `c16af72`,
  `f2196fd`, `5383736`, `a0050d6`) ; `tests/test-arg-parser.cpp` n'est pas vérifié.

#### Scénario : le bloc brouillon part sur la 3060

- Étant donné Qwen4 avec `--mtp-device CUDA1` et `-lv 4`
- Quand le serveur charge le modèle
- Alors le journal dit « layer  40 assigned to device CUDA1 (mtp_device) » et le cache du
  brouillon est alloué sur CUDA1

#### Scénario : une valeur fausse est refusée

- Étant donné `--mtp-device CUDA0,CUDA1` ou `--mtp-device NOT_A_DEVICE`
- Quand le serveur lit ses arguments
- Alors il refuse de démarrer

Test : `test-arg-parser` (bloc « --mtp-device: default, one device, refusals »).

### Outils du fork — `d7912dfcb`

[`snotra/mix.sh`](snotra/mix.sh), [`snotra/build.sh`](snotra/build.sh),
[`snotra/resoudre-33562.py`](snotra/resoudre-33562.py). Aucun effet sur le binaire.

## 4. Branches à côté de `snotra`

`snotra-voisin`, `snotra-cache` et `point-reprise-entete` sont entrées dans `snotra` le 23/12 et
sont en service depuis `c2fd3d9eb`. Leurs fiches restent ici.

- `snotra-voisin` : `snotra` plus trois correctifs du « mauvais voisin » (une longue lecture de
  contexte bloque l'écriture des autres places), non posés :
  [unslothai#704](https://github.com/unslothai/llama.cpp/pull/704)
  (`LLAMA_SERVER_PREFILL_BUSY_MAX`, brouillon ouvert), le correctif « le plus court d'abord » du
  [commentaire du 22/12 de ggml-org#34362](https://github.com/ggml-org/llama.cpp/issues/34362#issuecomment-7942689814)
  (pas de PR), [unslothai#781](https://github.com/unslothai/llama.cpp/pull/781)
  (`LLAMA_SERVER_CACHE_HYBRID_KEEP`, ouverte). Compilée sur le boîtier sans CUDA le 22/12 ;
  `test-server-component`, `test-server-prompt-cache` et `test-arg-parser` passent.
- `snotra-cache` : `snotra-voisin` plus le cache de prompts sur disque,
  [ggml-org#32303](https://github.com/ggml-org/llama.cpp/pull/32303) (`--cache-disk`), non posé.
  Fiche ci-dessous.
- `point-reprise-entete` : `snotra-cache` plus le point de reprise de fin d'en-tête gardé et la
  ligne de reprise en nombres (Snotra, local), non posé. Fiche ci-dessous.
- `inkling-kv-suspend` : notre patch `0001-kv-unified-marge-et-pause.patch` (dépôt Snotra,
  `boitier/llama-inkling/patches/`) sur le mix `b12649-mix-c7059d6` pour lequel il a été écrit.
  Pas en service ; ne s'applique pas sur `snotra`, où #33562 tient ce rôle.

### Cache de prompts sur disque — `snotra-cache`, commits `722525926` et `9c9140e85`

- Source : [ggml-org#32303](https://github.com/ggml-org/llama.cpp/pull/32303), commit de fusion
  `571cefad8a0a65ffe1301f55d919b841d0da36bb`, cherry-pick sur `snotra-voisin` le 22/12. Conflits
  de contexte seulement, résolus en gardant les deux côtés (liste dans le message du commit).
  Deux retouches pour unslothai#781 : la boucle `LLAMA_SERVER_CACHE_KEEP_NEXT` d'`alloc()` passe
  par le disque avant d'évincer, et `update_prompt_cache()` suit la nouvelle signature de
  `find_better()`.
- Amont : fusionnée le 16/12/2026. Pas dans `b13171`.
- Unsloth : absente de la liste d'épingles de `b13171-mix-036ab38` (22/12).
- En service : oui, depuis `c2fd3d9eb` (23/12, 11:09).
- Compatibilité lue dans le code : l'état sur disque est celui du cache en mémoire vive (même
  `llama_state_seq_get_data` par place, donc valable avec `--kv-unified`) ; l'identifiant de
  compatibilité couvre la mémoire récurrente (`rs_replay`) et le brouillon MTP ; un fichier garde
  les points de reprise de la dernière requête et ceux du début des premier et dernier messages
  utilisateur. Le disque ne reçoit que ce que `-cram` évince : `-cram` reste obligatoire.
- [ggml-org#32358](https://github.com/ggml-org/llama.cpp/pull/32358) (partage de préfixe) n'est
  pas porté : elle se désactive d'elle-même sur une mémoire à retour borné (« not supported by
  the memory of this model »), et Qwen4 démarre avec `n_rs_seq = 2` (journal du 21/12), donc
  ce type de mémoire. Le portage changerait l'ordre de lecture des cellules du cache KV pour
  tous les modèles, sans gain pour Qwen4.

#### Scénario : une conversation évincée de la mémoire vive revient du disque

- Étant donné `--cache-ram N --cache-disk DOSSIER` et une conversation plus longue que
  `--cache-disk-min-tokens`
- Quand le cache en mémoire vive l'évince, puis qu'une requête reprend cette conversation
- Alors le serveur relit le fichier au lieu de recalculer le prompt, et `/metrics` compte
  `llamacpp:prompt_cache_disk_loads_total`

Test : `test-server-component` (`server_tokens/get_hash`, `server_prompt_cache_disk`). Le cas
« deux serveurs partagent le dossier » échouait ici à chaque passage : deux enregistrements de
suite reçoivent la même date de fichier sous Linux 6.12. `9c9140e85` les espace de 20 ms, sans
toucher au code du cache. Aussi :
`tools/server/tests/unit/test_cache_disk.py` (demande un petit modèle, non joué ici) ;
`llama-server --help | grep cache-disk`.

### Point de reprise de fin d'en-tête — `point-reprise-entete`, commit `0b8f085ed`

- Source : locale (Snotra), diagnostic du 23/12 : chaque conversation neuve relisait l'en-tête
  fixe de Qwen4 (consignes et définitions d'outils, environ 42 000 jetons : point de reprise à
  42 329, sur une première requête de 44 235 ; 39 à 47 s), parce que
  `--ctx-checkpoints 8` efface d'abord les plus anciens points de reprise, dont celui de la fin
  de l'en-tête.
- Amont : rien d'équivalent (`gh search prs` sur ggml-org et unslothai, 23/12).
- En service : oui, depuis `c2fd3d9eb` (23/12, 11:09).
- Ce qui change : la politique d'effacement sort de `create_checkpoint` dans
  `server_prompt::make_room_for_checkpoint`. Le point de reprise de fin d'en-tête (le dernier à
  `n_system` ou avant, `n_system` = début du premier message utilisateur) n'est jamais effacé
  tant que `--ctx-checkpoints` dépasse 1. Avec `LLAMA_SERVER_CACHE_CKPT_TRIM`, la copie du cache
  en mémoire vive le retire en dernier. Le disque le gardait déjà (`select_checkpoints`).
- Journal : une ligne INFO par requête, des nombres seulement : `prompt reuse: n_prompt,
  n_cached, n_prefix, n_ckpt, n_past, n_process`.
- Compromis : dans une conversation longue, une des `--ctx-checkpoints` places (8 en prod) est
  prise par le point de fin d'en-tête. Il reste 7 points récents pour revenir en arrière après une
  divergence en cours de conversation (régénération, édition d'un message).
- Limite connue, hors du patch : le cache en mémoire vive choisit l'état à recharger sur le seul
  préfixe commun, sans regarder où sont ses points de reprise, et refuse une entrée dont la part
  gardée `f_keep` (préfixe commun / longueur de l'entrée) est sous 0,25
  (`is_better_match`, `tools/server/server-slot-sched.cpp` ligne 518, appelée par
  `server_prompt_cache::find_better` ligne 900). Une conversation neuve, qui ne partage que
  l'en-tête, ne peut donc pas recharger une entrée de plus d'environ 169 000 jetons
  (42 329 / 0,25). Si le cache en mémoire vive ne contient que de longues conversations,
  l'en-tête sera relu malgré le patch.

#### Scénario : une conversation neuve reprend l'en-tête depuis le cache

- Étant donné un modèle à mémoire hybride, `--ctx-checkpoints 8`, et une conversation de plus de
  8 tours dans le cache
- Quand une conversation neuve arrive avec le même en-tête
- Alors le point de reprise de fin d'en-tête est restauré et l'en-tête n'est pas relu : la ligne
  `prompt reuse` montre `n_ckpt` égal à la fin de l'en-tête et `n_process` égal à la partie
  variable seulement

#### Scénario : le point de reprise de fin d'en-tête n'est jamais effacé

- Étant donné une liste de points de reprise pleine
- Quand le serveur fait de la place pour un nouveau point, ou que le cache en mémoire vive rogne
  sa copie
- Alors c'est le plus ancien des autres points qui part, jamais celui de la fin de l'en-tête ;
  avec une seule place, ou sans message utilisateur, rien ne change

Test : `test-server-prompt-cache` (`system_checkpoint`, `new_conversation_resumes`,
`ckpt_trim_keeps_system`, `reuse_summary`). Compilé et joué sous Windows (MSVC, sans CUDA) le
23/12 ; `test-server-component` reste vert.

### Reprise partielle sans effacer l'entrée — commits `100aeec82` et `cb10a6f3e`

- Source : locale (Snotra), défaut du 23/12 à 14:01 : une conversation neuve a repris 23 429
  jetons d'une entrée de 48 031 jetons du cache en mémoire vive ; `server_prompt_cache::load`
  a sorti l'entrée du cache (`std::move` puis `states.erase`), et la conversation à qui elle
  appartenait a relu 48 076 jetons depuis zéro.
- Amont : [ggml-org#24143](https://github.com/ggml-org/llama.cpp/pull/24143), ouverte depuis le
  04/06/2026, même défaut ; elle garde l'entrée à chaque reprise, sans seuil ni cas du disque
  (antérieure à #32303), sur l'ancien `server-task.cpp`. Voisine :
  [ggml-org#34873](https://github.com/ggml-org/llama.cpp/pull/34873), ouverte, protège l'entrée à
  restaurer quand `alloc()` fait de la place. Rien chez unslothai (`gh search prs`, 23/12).
- En service : non.
- Ce qui change : la décision sort de `load` dans `server_prompt_cache::take`. Entrée reprise en
  entier (préfixe commun = sa longueur) : elle quitte le cache, comme avant. Entrée reprise en
  partie, sous `server_prompt_cache::keep_partial_max` (0,9) : la place reçoit une copie du prompt
  (jetons, points de reprise partagés) et l'entrée reste. Au-dessus du seuil, ou pour une entrée
  qui vient d'être relue du disque, elle quitte la mémoire vive comme avant. L'état lui-même n'a
  jamais été déplacé : il est restauré depuis l'entrée.
- Coût : l'entrée gardée occupe le cache en mémoire vive à côté de l'état que la place y
  enregistrera ensuite ; `-cram` borne le total et évince les plus anciennes, vers le disque. Les
  points de reprise partagés par les deux comptent deux fois dans la taille : l'éviction arrive un
  peu tôt, la borne n'est jamais dépassée.
- Pourquoi le seuil : la conversation propriétaire qui revient avec une fin un peu différente
  (régénération, fin retokenisée) reprend plus de 98 % de son entrée (3 des 12 reprises partielles
  du journal de Qwen4 le 23/12 depuis 11:10) ; sa place enregistre ensuite l'état neuf, et
  `alloc()` ne retire que les préfixes exacts : sans le seuil, une copie périmée restait.
- Pourquoi pas le disque : le fichier reste sur le disque après la lecture ; une copie en mémoire
  vive chassait des entrées plus récentes (une entrée de 92 196 jetons pèse 1,7 Gio, 14 % de
  `-cram 12288`).

#### Scénario : une conversation neuve ne détruit plus l'entrée d'une autre

- Étant donné une conversation A rangée dans le cache en mémoire vive
- Quand une conversation B reprend seulement le début de A (même en-tête, moins de 90 % de A),
  puis que A revient
- Alors A repart de son entrée : la ligne `prompt reuse` de A montre `n_past` proche de sa
  longueur, pas `n_past = 0`

#### Scénario : une entrée reprise en entier, ou presque, quitte toujours le cache

- Étant donné une entrée dont tout le prompt, ou plus de 90 %, est le début de la nouvelle requête,
  ou une entrée qui vient d'être relue du disque
- Quand la place la recharge
- Alors l'entrée quitte le cache en mémoire vive, comme avant le patch

Test : `test-server-prompt-cache` (`take` : reprise à 48 %, 49 %, 98 %, entière, et depuis le
disque). Rouge avant chaque correctif (« partial: the entry stays in the cache » ; puis « 98 %: the
entry leaves the cache » et « from disk, partial: the entry leaves the RAM »), vert après ;
compilé sur le boîtier. Le câblage de `load` (choix de l'entrée, `from_disk`) n'a pas de test sans
modèle.

### Places réservées au juge — branche `place-juge`, commits `9f91b4dec` et `dee5834af`

- Source : locale (Snotra), tranche T4 du mode auto de LibreChat, option (a) choisie par Yvonnick
  le 31/12. Le juge vise la place 8 de Qwen4 par `id_slot` ; sans réservation, le choix
  automatique la donne aussi aux agents, et le juge attend puis évince leur cache.
- Amont : rien de cherché chez ggml-org ni unslothai le 31/12 (à faire avant un portage).
- En service : non.
- Ce qui change : `--slots-reserved N` (`LLAMA_ARG_SLOTS_RESERVED`) réserve les N dernières places.
  Une requête sans `id_slot` ne les prend jamais : ni par similarité, ni comme place vide ou la
  plus ancienne, ni comme place d'une requête fille (`get_free_slots`). Une requête avec `id_slot`
  les prend comme avant, et attend si la place travaille. Par défaut 0 : rien ne change. Toutes
  les places réservées : le serveur refuse de démarrer. `n_cmpl` et les groupes de la route
  `/decision` sont bornés aux places non réservées (`dee5834af`) : au-delà, la requête est refusée
  au lieu d'attendre sans fin des places filles.
- Coût : les requêtes sans `id_slot` ont N places de moins ; une place réservée vide ne sert à
  personne d'autre.

#### Scénario : une requête sans id_slot ne prend jamais une place réservée

- Étant donné `-np 9 --slots-reserved 1`, les places 0 à 7 occupées et la place 8 libre
- Quand une requête arrive sans `id_slot`
- Alors elle attend une place de 0 à 7 ; la place 8 reste libre

#### Scénario : la requête du juge prend sa place

- Étant donné la place 8 réservée et libre, et une conversation qui tient la place 0 avec le même
  début de prompt
- Quand une requête arrive avec `id_slot: 8`
- Alors elle prend la place 8 (« selected slot by id (8) » au journal)

Test : `test-server-component` (`server_slot_sched_reserved` : autres places occupées,
similarité, requête par id, nombre de complétions, places libres). Rouge avant `9f91b4dec`
(4 assertions sur 9), puis rouge avant `dee5834af` sur le nombre de complétions ; vert après,
14 assertions. Les cas « requête par id » caractérisent des chemins inchangés. Compilé et joué
sous Windows (MSVC 14.51, sans CUDA) le 31/12, avec `test-server-component` entier (75 tests),
`test-server-prompt-cache` et `test-arg-parser` verts. Le câblage dans `server-context.cpp`
(refus au démarrage, groupes de `/decision`) n'a pas de test sans modèle.
