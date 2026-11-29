# Contrats d'interface `AudioTranscriber`

Document de référence pour garantir le respect exact des signatures, paramètres,
formats de données et fichiers échangés.

## 1. Point d'entrée public (`audio_transcriber`)
- `__version__: str` : version courante du paquet (ex. `"0.2.0"`).
- `SUPPORTED_AUDIO_EXTENSIONS: FrozenSet[str]` :
  `{".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma", ".aup3"}`.
- `SUPPORTED_VIDEO_EXTENSIONS: FrozenSet[str]` :
  `{".mp4", ".mov", ".mts", ".m2ts", ".3gp", ".mpg", ".mpeg", ".wmv", ".mkv", ".avi", ".webm"}`.
- `SUPPORTED_EXTENSIONS: FrozenSet[str]` : union des extensions audio et vidéo prises en charge.
- `CODEC_TO_EXTENSION: Dict[str, str]` : table de correspondance codec interne -> extension
  de remux sans perte (`aac`/`alac` -> `.m4a`, `mp3` -> `.mp3`, `flac` -> `.flac`,
  `opus` -> `.opus`, `vorbis` -> `.ogg`, `wmav1`/`wmav2` -> `.wma`).
- `VIDEO_EXT_TO_AUDIO_EXT: Dict[str, str]` : extension cible par défaut selon le conteneur vidéo.
- `is_supported_media(file_path: str) -> bool` : retourne `True` si l'extension du fichier
  appartient à `SUPPORTED_EXTENSIONS`.

## 2. Configuration (`audio_transcriber.config.TranscriberConfig`)
Dataclass regroupant les paramètres d'exécution :
- `model_size: str = "base"` : taille du modèle Whisper (`"tiny"`, `"base"`, `"small"`, `"medium"`, `"large-v3"`).
- `device: str = "cpu"` : périphérique d'inférence (`"cpu"`, `"cuda"`, `"auto"`).
- `compute_type: str = "int8"` : précision numérique CTranslate2 (`"int8"`, `"float16"`, `"float32"`).
- `language: str | None = None` : code langue ISO-639-1 forcé (ex. `"fr"`) ou `None` pour auto-détection.
- `beam_size: int = 5` : largeur de faisceau du décodage Whisper.
- `vad_filter: bool = True` : active le filtrage d'activité vocale (VAD) avant transcription.
- `enable_diarization: bool = True` : active l'attribution automatique des interlocuteurs.
- `max_speakers: int = 6` : nombre maximal de profils vocaux distincts attribués.
- `speaker_prefix: str = "Interlocuteur"` : préfixe des libellés générés (`Interlocuteur_1`, `Interlocuteur_2`...).
- `similarity_threshold: float = 0.82` : seuil de similarité cosinus `[0.0, 1.0]` pour rattacher un segment
  à une empreinte vocale existante.
- `cache_dir: str = ""` : répertoire local des modèles Whisper (défaut : `~/.cache/audio_transcriber`).
- `profiles_path: str = ""` : chemin vers le fichier JSON persistant des empreintes vocales (vide = mémoire seule).
- `resolve_cache_dir() -> str` : crée et retourne le chemin absolu du cache local des modèles.
## 3. Moteur principal & Extraction (`AudioTranscriber` & `audio_extractor`)
- `AudioTranscriber(config: Optional[TranscriberConfig] = None, model_override: Optional[Any] = None)` :
  instancie le moteur (chargement paresseux du modèle Whisper avec priorité au cache hors-ligne).
- `transcribe(file_path: str, stop_event: Optional[threading.Event] = None, on_segment: Optional[Callable[[TranscriptSegment], None]] = None) -> TranscriptionResult` :
  - Transcrit un média supporté (`.wav`, `.mp3`, `.mp4`, `.aup3`, etc.) et renseigne `seg.speaker` si
    `enable_diarization` est actif.
  - `stop_event` : interrompt proprement la boucle dès que `stop_event.is_set()` est vrai.
  - `on_segment` : rappel invoqué en temps réel à chaque `TranscriptSegment` produit.
  - Lève `FileNotFoundError` si `file_path` est absent.
- `extract_audio(video_path: str, output_path: Optional[str] = None) -> str` (fonction ou méthode statique
  `AudioTranscriber.extract_audio`) :
  - Extrait la piste audio d'une vidéo par remux sans perte ou conversion PCM `.wav` 16 bits.
  - Si `output_path` est `None` ou un dossier, déduit automatiquement le nom et l'extension cible.
  - Lève `FileNotFoundError` si la vidéo est introuvable, `ValueError` si aucune piste audio n'est
    exploitable, ou `RuntimeError` si le conteneur cible explicite échoue.
- `infer_audio_extension(video_path: str, codec_name: Optional[str] = None) -> str` :
  retourne l'extension audio recommandée (`.m4a`, `.opus`, `.mp3`, `.flac`, `.ogg`, `.wma` ou `.wav`).

## 4. Diarisation & profils vocaux (`SpeakerDiarizer`)
- `SpeakerDiarizer(max_speakers=6, similarity_threshold=0.82, speaker_prefix="Interlocuteur", profiles_path="")` :
  gère les centroïdes vocaux (stéréo bi-canal ou empreinte spectrale 17 dimensions sous NumPy).
- `assign_speakers(file_path: str, segments: List[TranscriptSegment]) -> List[str]` :
  renseigne `seg.speaker` en place et retourne la liste ordonnée des locuteurs détectés.
- `rename_speaker(old_label: str, new_label: str) -> bool` : renomme un profil vocal et sauvegarde le JSON
  si `profiles_path` est défini (retourne `False` si introuvable ou collision de nom).
- `save_profiles(file_path: Optional[str] = None) -> str` & `load_profiles(file_path: Optional[str] = None) -> int` :
  sérialise de façon atomique / recharge les empreintes vocales au format JSON `{"version": 2, "profiles": [...]}`.
- `clear_profiles() -> None` : vide les profils vocaux en mémoire.

## 5. Modèles de sortie (`TranscriptSegment` & `TranscriptionResult`)
- `TranscriptSegment(start: float, end: float, text: str, speaker: str = "")` :
  - `format_mmss() -> str` (`"[MM:SS]"`), `format_lrc_timestamp() -> str` (`"[MM:SS.cc]"`),
    `to_dict() -> dict[str, Any]`.
- `TranscriptionResult(source_path: str, language: str = "", duration: float = 0.0, speakers: list[str], segments: list[TranscriptSegment])` :
  - `to_plain_text() -> str` : lignes de texte brut séparées par `\n`.
  - `to_timestamped_text(include_speaker: bool = True) -> str` : `"[MM:SS] Interlocuteur_1 : Texte"`.
  - `to_lrc_text(include_speaker: bool = True) -> str` : `"[MM:SS.cc] Interlocuteur_1 : Texte"`.
  - `to_dict() -> dict[str, Any]` : dictionnaire complet sérialisable en JSON.
