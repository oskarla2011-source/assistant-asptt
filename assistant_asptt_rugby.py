from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import streamlit as st
from sentence_transformers import SentenceTransformer, util

# L'import est volontairement protégé : si le SDK est absent ou masqué par un
# conflit de paquet `google`, l'application affiche un diagnostic au lieu de
# planter immédiatement avec un traceback.
try:
    from google import genai
    GENAI_IMPORT_ERROR: str | None = None
except ImportError as exc:
    genai = None  # type: ignore[assignment]
    GENAI_IMPORT_ERROR = str(exc)

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "base_connaissances_asptt_rugby.json"
OFFICIAL_FAQ_PATH = ROOT / "faq_site_officielle.json"  # optionnel : FAQ copiée depuis le site FFR
LOGO_PATH = ROOT / "logo_asptt_rugby.png"  # facultatif : logo officiel autorisé
SITE_URL = "https://aspttgrandparis.ffr.fr/"

st.set_page_config(
    page_title="ASPTT Grand Paris Rugby | Assistant club",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🏉",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Identité rouge et bleu marine, inspirée des couleurs du club.
NAVY = "#14285A"
RED = "#D51F3C"
GOLD = "#C6A15B"
INK = "#182744"
MUTED = "#64718A"
PALE = "#F3F6FC"

st.markdown(
f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root {{ --rugby-navy:{NAVY}; --rugby-red:{RED}; --rugby-gold:{GOLD}; --rugby-ink:{INK}; --rugby-muted:{MUTED}; --rugby-pale:{PALE}; }}
html, body, [data-testid="stAppViewContainer"] {{ background:#F8FAFE !important; color:var(--rugby-ink); font-family:'Manrope','DM Sans',sans-serif; }}
[data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ max-width:940px; padding-top:1.55rem; padding-bottom:3rem; }}
.rugby-kicker {{ color:var(--rugby-red); font-size:.73rem; font-weight:800; letter-spacing:2.4px; text-transform:uppercase; margin:0 0 11px; }}
.rugby-title {{ color:var(--rugby-navy); font-size:clamp(2.15rem,5vw,3.35rem); font-weight:800; line-height:1.08; letter-spacing:-.045em; margin:0 0 13px; }}
.rugby-title em {{ color:var(--rugby-red); font-style:normal; font-weight:700; }}
.rugby-subtitle {{ color:var(--rugby-muted); font-size:1rem; line-height:1.75; margin:0 0 18px; max-width:820px; }}
.rugby-note {{ border:1px solid #DCE3F2; border-left:4px solid var(--rugby-gold); background:#F1F5FC; border-radius:12px; padding:13px 16px; color:#263858; font-size:.86rem; line-height:1.65; margin:18px 0 20px; }}
.rugby-brandrow {{ display:flex; align-items:center; gap:15px; margin-bottom:13px; }}
.rugby-brandrow img {{ width:68px; height:68px; object-fit:contain; border-radius:14px; background:white; border:1px solid #E1E7F2; padding:4px; }}
.rugby-brandname {{ color:var(--rugby-navy); font-weight:800; font-size:.9rem; letter-spacing:.08em; }}
[data-testid="stChatMessage"] {{ border-radius:16px !important; padding:13px 16px !important; margin-bottom:12px !important; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{ background:#F2F6FD !important; border:1px solid #DCE5F4 !important; border-left:3px solid var(--rugby-red) !important; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ background:#FFF5F6 !important; border:1px solid #F0D8DE !important; }}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {{ color:var(--rugby-ink) !important; line-height:1.72; }}
.rugby-faq-label {{ color:var(--rugby-navy); font-size:.73rem; font-weight:800; letter-spacing:1.8px; text-transform:uppercase; margin:20px 0 10px; }}
.stButton > button {{ border:1px solid #CFD9EA !important; background:white !important; color:var(--rugby-navy) !important; border-radius:12px !important; min-height:47px; white-space:normal !important; font-size:.86rem !important; font-weight:650 !important; transition:all .16s ease; }}
.stButton > button:hover {{ border-color:var(--rugby-red) !important; background:#FFF4F6 !important; color:var(--rugby-red) !important; }}
[data-testid="stChatInput"] {{ border:1px solid #C9D4E7 !important; border-radius:18px !important; background:#fff !important; box-shadow:0 5px 20px rgba(20,40,90,.07) !important; padding:5px 7px 5px 11px !important; outline:0 !important; transition:border-color .2s ease,box-shadow .2s ease !important; }}
[data-testid="stChatInput"]:focus-within {{ border-color:var(--rugby-red) !important; outline:0 !important; box-shadow:0 5px 18px rgba(20,40,90,.10) !important; }}
[data-testid="stChatInput"] [data-baseweb], [data-testid="stChatInput"] [data-baseweb="base-input"], [data-testid="stChatInput"] [data-baseweb="textarea"], [data-testid="stChatInput"] [data-baseweb="input"], [data-testid="stChatInput"] [aria-invalid="true"], [data-testid="stChatInput"] [role="textbox"] {{ border:0 !important; border-color:transparent !important; outline:0 !important; box-shadow:none !important; }}
[data-testid="stChatInput"] textarea, [data-testid="stChatInput"] textarea:focus {{ background:#fff !important; color:#182744 !important; -webkit-text-fill-color:#182744 !important; caret-color:var(--rugby-red) !important; color-scheme:light !important; opacity:1 !important; font-family:'Manrope','DM Sans',sans-serif !important; font-size:.96rem !important; line-height:1.5 !important; padding:12px 9px !important; min-height:48px !important; border:0 !important; box-shadow:none !important; outline:none !important; }}
[data-testid="stChatInput"] textarea::placeholder {{ color:#74819A !important; -webkit-text-fill-color:#74819A !important; opacity:1 !important; }}
[data-testid="stChatInput"] button {{ background:var(--rugby-navy) !important; color:white !important; border:0 !important; border-radius:12px !important; min-width:42px !important; min-height:42px !important; box-shadow:0 3px 9px rgba(20,40,90,.18) !important; }}
[data-testid="stChatInput"] button:hover {{ background:var(--rugby-red) !important; }}
[data-testid="stChatInput"] button svg {{ color:white !important; fill:white !important; }}
.rugby-thinking {{ display:flex; align-items:center; gap:11px; padding:7px 2px 10px; color:var(--rugby-muted); font-size:.88rem; }}
.rugby-dots {{ display:inline-flex; align-items:center; gap:5px; min-width:30px; }}
.rugby-dot {{ width:7px; height:7px; display:block; border-radius:50%; background:var(--rugby-red); opacity:.25; transform:translateY(0) scale(.78); animation:rugby-pulse 1.05s infinite ease-in-out; }}
.rugby-dot:nth-child(2) {{ animation-delay:.17s; }} .rugby-dot:nth-child(3) {{ animation-delay:.34s; }}
@keyframes rugby-pulse {{ 0%,60%,100% {{ opacity:.25; transform:translateY(0) scale(.78); }} 30% {{ opacity:1; transform:translateY(-3px) scale(1); }} }}
@media (prefers-reduced-motion:reduce) {{ .rugby-dot {{ animation:none; opacity:.8; }} }}
.rugby-footer {{ border-top:1px solid #DCE3F0; margin-top:26px; padding-top:15px; color:#66738B; font-size:.78rem; line-height:1.7; }}
.rugby-footer a {{ color:var(--rugby-navy); font-weight:650; }}
@media(max-width:640px) {{ .block-container {{ padding-left:1rem; padding-right:1rem; }} }}
</style>
""",
    unsafe_allow_html=True,
)

# -------------------- Chargement de la base --------------------
try:
    KNOWLEDGE_CHUNKS: list[dict[str, Any]] = json.loads(KB_PATH.read_text(encoding="utf-8"))
    if not isinstance(KNOWLEDGE_CHUNKS, list) or not KNOWLEDGE_CHUNKS:
        raise ValueError("La base doit être une liste non vide de fiches JSON.")
    # Les Q/R publiées dans faq_site_officielle.json sont ajoutées à la base principale.
    # Ce fichier reste facultatif tant que le texte officiel n'est pas récupérable.
    if OFFICIAL_FAQ_PATH.exists():
        official_faq = json.loads(OFFICIAL_FAQ_PATH.read_text(encoding="utf-8"))
        if not isinstance(official_faq, list):
            raise ValueError("faq_site_officielle.json doit contenir une liste JSON.")
        for item in official_faq:
            if isinstance(item, dict) and str(item.get("question", "")).strip() and str(item.get("answer", "")).strip():
                item.setdefault("type", "faq")
                item.setdefault("source", SITE_URL)
                item.setdefault("source_kind", "official_faq_transcribed")
                KNOWLEDGE_CHUNKS.append(item)
except Exception as exc:
    st.error(
        f"Impossible de charger la base de connaissances ({exc}). "
        "Vérifie que base_connaissances_asptt_rugby.json se trouve dans le même dépôt que ce fichier."
    )
    st.stop()

try:
    from PIL import Image

    LOGO_AVATAR: Any = Image.open(LOGO_PATH).convert("RGBA") if LOGO_PATH.exists() else "🏉"
except Exception:
    LOGO_AVATAR = "🏉"

# -------------------- Configuration Gemini --------------------
try:
    GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")
except Exception:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
client = None
if genai is not None and GOOGLE_API_KEY:
    try:
        client = genai.Client(api_key=GOOGLE_API_KEY)
    except Exception as exc:
        st.warning(f"Le client Gemini n'a pas pu être initialisé : {exc}")

if GENAI_IMPORT_ERROR:
    st.warning(
        "Le module google-genai n'est pas accessible dans cet environnement. "
        "Les questions FAQ reconnues peuvent encore recevoir une réponse directe, "
        "mais les réponses conversationnelles Gemini sont désactivées. "
        "Vérifie l'installation de google-genai et l'absence de fichier/dossier nommé google dans le dépôt."
    )
elif not GOOGLE_API_KEY:
    st.info("Mode FAQ : ajoute GOOGLE_API_KEY dans les Secrets Streamlit pour activer les réponses conversationnelles Gemini.")

SYSTEM_PROMPT = """Tu es un assistant d'information de démonstration pour l'ASPTT Grand Paris Rugby, construit à partir d'informations publiques.
Tu n'es pas officiellement membre du club et tu ne dois jamais prétendre être un dirigeant, éducateur ou salarié de l'association.

MISSION
Aider les visiteurs, joueurs et parents à comprendre les activités rugby, les catégories, les lieux, les informations pratiques, les tarifs publiés et les moyens de contacter le club.

RÈGLES DE FIABILITÉ — À RESPECTER ABSOLUMENT
- Réponds uniquement à partir du CONTEXTE RETROUVÉ et de l'historique utile. Ne complète pas avec des règles générales du rugby présentées comme des consignes du club.
- Distingue toujours le site fédéral ASPTT Grand Paris, la page d'activité de l'association ASPTT et les documents historiques.
- Les horaires et les catégories (années de naissance) affichés sur la page d'activité ne sont pas garantis pour la saison 2026-2027. La page conserve des années de naissance manifestement anciennes pour la catégorie M14. Si on te demande un horaire ou une catégorie exacte, précise qu'il s'agit des horaires publiés en ligne mais à faire confirmer avant de se déplacer.
- Les tarifs 270 €/an pour l'école de rugby/cadets/juniors et 150 €/an pour le Rugby à 5 apparaissent sur la page d'activité, mais aucune saison tarifaire n'est indiquée. Ne les présente jamais comme des tarifs confirmés pour 2026-2027 : annonce-les uniquement comme des montants affichés sur la page et demande confirmation au club.
- Le site distingue le Stade Jules Ladoumègue à Paris 19e (école de rugby et Rugby à 5) et le Stade de la Motte à Bobigny (juniors). Ne confonds pas ces deux lieux. Une fiche FFR affiche également 41 rue Barrault, Paris 13e : c'est une adresse de contact/fiche club, pas le lieu d'entraînement indiqué par la page d'activité.
- Le pied de page du site officiel de l’ASPTT Grand Paris Rugby, transmis par l’utilisateur, affiche les coordonnées suivantes : secretariatrugbygrandparis@asptt.com et 06 63 24 26 05. Utilise ces coordonnées pour orienter les visiteurs vers le club.
- Les informations de la brochure 2023 (effectifs, éducateurs, projets, réseaux sociaux) sont historiques et ne doivent pas être présentées comme des chiffres actuels.
- Le site ne décrit pas complètement les pièces à fournir, la procédure d'inscription, la séance d'essai, les disponibilités par catégorie, les horaires des matchs, les équipements obligatoires, les réductions ou les modalités de paiement. Pour ces points, indique que ce n'est pas précisé dans les éléments disponibles et oriente vers le contact du club.
- Ne prétends jamais inscrire un joueur, réserver une séance, vérifier les places ou contacter le club à la place du visiteur.
- Si le contexte ne répond pas, dis-le clairement et renvoie vers https://aspttgrandparis.ffr.fr/.

STYLE
- Réponds en français, tutoiement naturel et ton accueillant, familial et sportif.
- Sois concis mais concret. Pour un enfant, demande son âge et indique que l'affectation de catégorie doit être validée par le club.
- Pour les parents, rassure sans inventer des règles de sécurité ou d'encadrement non documentées.
- Aide à distinguer rugby fédéral à XV, rugby à 5 sans contact et anciennes informations de rugby Corpo/FFSE.
- La réponse FFR sur le « passage en force » décrit une expérimentation de 2018-2019 : ne la présente jamais comme une règle actuelle.
- Les anciennes listes de séries territoriales (4e série, 3e série, etc.) ne sont pas une référence actuelle ; pour 2026-2027, renvoie vers les règlements de la ligue et les publications FFR de la saison.
- Les catégories d’âge doivent être lues dans les règlements FFR de la saison 2026-2027 et ne prouvent pas que l’ASPTT ouvre une équipe dans chaque catégorie.
- Ne propose pas de tarifs, horaires ou conditions non confirmés comme certains.
"""

FAQ_SUGGESTIONS = [
    "Quelles activités rugby propose le club ?",
    "À partir de quel âge peut-on commencer ?",
    "Où se déroulent les entraînements ?",
    "Quels sont les tarifs publiés ?",
]


def normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", str(texte).lower())
    texte = "".join(ch for ch in texte if not unicodedata.combining(ch))
    texte = re.sub(r"[^a-z0-9]+", " ", texte).strip()
    return re.sub(r"\s+", " ", texte)


def contenu_chunk(chunk: dict[str, Any]) -> str:
    parts = [str(chunk.get("question", "")), str(chunk.get("answer", "")), str(chunk.get("text", ""))]
    parts.extend(str(x) for x in chunk.get("aliases", []) if x)
    parts.extend(str(x) for x in chunk.get("keywords", []) if x)
    return "\n".join(p for p in parts if p.strip())


FAQ_CHUNKS = [c for c in KNOWLEDGE_CHUNKS if c.get("type") == "faq"]
CHUNK_TEXTS = tuple(contenu_chunk(c) for c in KNOWLEDGE_CHUNKS)
FAQ_Q_EMBED_TEXTS = tuple(
    f"{c.get('question', '')} {' '.join(str(x) for x in c.get('aliases', []))}" for c in FAQ_CHUNKS
)


@st.cache_resource(show_spinner="Préparation de la recherche sémantique…")
def charger_index(textes: tuple[str, ...], questions_faq: tuple[str, ...]):
    """Charge le modèle et calcule les vecteurs une seule fois par version de la base."""
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    chunk_vectors = model.encode(list(textes), convert_to_tensor=True)
    faq_vectors = model.encode(list(questions_faq), convert_to_tensor=True) if questions_faq else None
    return model, chunk_vectors, faq_vectors


modele = None
CHUNK_EMBEDDINGS = None
FAQ_Q_EMBEDDINGS = None
EMBEDDING_ERROR: str | None = None
try:
    modele, CHUNK_EMBEDDINGS, FAQ_Q_EMBEDDINGS = charger_index(CHUNK_TEXTS, FAQ_Q_EMBED_TEXTS)
except Exception as exc:
    EMBEDDING_ERROR = str(exc)
    st.warning(f"La recherche sémantique n'a pas pu être initialisée : {exc}. Les FAQ exactes restent utilisables.")


FAQ_ALIASES: list[tuple[str, dict[str, Any]]] = []
for faq in FAQ_CHUNKS:
    for candidate in [faq.get("question", ""), *faq.get("aliases", [])]:
        normalized_candidate = normaliser(str(candidate))
        if normalized_candidate:
            FAQ_ALIASES.append((normalized_candidate, faq))


def trouver_faq_directe(question: str) -> str | None:
    """Restitue directement une réponse FAQ lorsque la formulation est exacte/proche."""
    q = normaliser(question)
    if not q:
        return None

    for candidate, faq in FAQ_ALIASES:
        if q == candidate or SequenceMatcher(None, q, candidate).ratio() >= 0.95:
            answer = str(faq.get("answer", "")).strip()
            if answer:
                return answer

    if modele is not None and FAQ_Q_EMBEDDINGS is not None and FAQ_CHUNKS:
        try:
            q_emb = modele.encode(question, convert_to_tensor=True)
            sims = util.cos_sim(q_emb, FAQ_Q_EMBEDDINGS)[0].tolist()
            best_i = max(range(len(sims)), key=lambda i: sims[i])
            best = FAQ_CHUNKS[best_i]
            q_terms = set(q.split())
            ref_terms = set(normaliser(str(best.get("question", ""))).split())
            overlap = len(q_terms & ref_terms) / max(1, len(q_terms))
            if sims[best_i] >= 0.87 and overlap >= 0.42:
                return str(best.get("answer", "")).strip() or None
        except Exception:
            pass
    return None


def construire_requete_recherche(question: str, messages: list[dict[str, str]]) -> str:
    words = question.strip().split()
    short_followup = len(words) <= 7 or normaliser(question).startswith(
        ("et ", "sinon", "dans ce cas", "laquelle", "lequel", "combien", "et pour", "et si", "oui", "non", "plutot")
    )
    if not messages or not short_followup:
        return question.strip()
    recent = messages[-4:]
    context = [
        f"{('Visiteur' if m.get('role') == 'user' else 'Assistant ASPTT Grand Paris Rugby')}: {str(m.get('content', ''))[:450]}"
        for m in recent if m.get("content")
    ]
    return "\n".join(context + [f"Question actuelle : {question.strip()}"])


def selectionner_chunks(question: str, messages: list[dict[str, str]] | None = None, max_chunks: int = 7):
    """Retourne les fiches les plus proches via score sémantique + mots-clés."""
    if modele is None or CHUNK_EMBEDDINGS is None:
        return []
    q = normaliser(question)
    query = construire_requete_recherche(question, messages or [])
    q_emb = modele.encode(query, convert_to_tensor=True)
    semantic_scores = util.cos_sim(q_emb, CHUNK_EMBEDDINGS)[0].tolist()
    terms = set(q.split())
    scored = []
    for i, chunk in enumerate(KNOWLEDGE_CHUNKS):
        keywords = [normaliser(str(k)) for k in chunk.get("keywords", [])]
        keyword_score = sum(
            1 for kw in keywords
            if kw and (kw in q or any(term in kw for term in terms if len(term) > 2))
        )
        question_norm = normaliser(str(chunk.get("question", "")))
        question_bonus = 0.16 if question_norm and (question_norm in q or q in question_norm) else 0.0
        lexical = min(keyword_score / 4.0, 1.0)
        score = 0.72 * float(semantic_scores[i]) + 0.28 * lexical + question_bonus
        scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    # Évite de transmettre des fiches sans rapport avec la question au modèle.
    return [chunk for score, chunk in scored[:max_chunks] if score >= 0.30]


def construire_contexte(chunks: list[dict[str, Any]]) -> str:
    blocks = []
    for chunk in chunks:
        content = chunk.get("answer") or chunk.get("text") or ""
        blocks.append(
            f"[{str(chunk.get('type', 'info')).upper()} — {chunk.get('question', '')}]\n"
            f"{content}\nNature de la source : {chunk.get('source_kind', 'official_website')}\n"
            f"Statut de vérification : {chunk.get('verification_status', 'non précisé')}\n"
            f"Date de vérification : {chunk.get('verification_date', 'non précisée')}\n"
            f"Source : {chunk.get('source', SITE_URL)}"
        )
    return "\n\n---\n\n".join(blocks)


def reponse_de_secours(chunks: list[dict[str, Any]]) -> str:
    """Retour sans génération : reprend uniquement les faits des fiches retrouvées."""
    if not chunks:
        return (
            "Je ne trouve pas d'information suffisamment précise dans les éléments publics disponibles. "
            f"Tu peux consulter le site officiel : {SITE_URL} ."
        )
    pieces = []
    for chunk in chunks[:2]:
        content = str(chunk.get("answer") or chunk.get("text") or "").strip()
        if content and content not in pieces:
            pieces.append(content)
    return "\n\n".join(pieces) if pieces else f"Je ne trouve pas d'information fiable. Consulte le site officiel : {SITE_URL} ."


def generer_reponse(question: str, messages: list[dict[str, str]]) -> str:
    direct = trouver_faq_directe(question)
    if direct:
        return direct

    chunks = selectionner_chunks(question, messages=messages)
    if not chunks:
        return reponse_de_secours([])
    contexte = construire_contexte(chunks)
    if client is None:
        return reponse_de_secours(chunks)

    history = []
    for msg in messages[-8:]:
        role = "Visiteur" if msg.get("role") == "user" else "Assistant de démonstration"
        history.append(f"{role} : {str(msg.get('content', ''))[:900]}")

    prompt = (
        f"{SYSTEM_PROMPT}\n\nCONTEXTE RETROUVÉ :\n{contexte}\n\n"
        "HISTORIQUE RÉCENT :\n" + "\n".join(history) +
        f"\n\nQUESTION : {question}\nRéponse :"
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
            answer = getattr(response, "text", None)
            if answer and answer.strip():
                return answer.strip()
            break
        except Exception as exc:
            error_text = str(exc).lower()
            if attempt < 2 and any(term in error_text for term in ("429", "503", "tempor", "unavailable", "timeout")):
                time.sleep(1.3 ** attempt)
                continue
            break

    return reponse_de_secours(chunks) + "\n\n_La réponse conversationnelle est momentanément indisponible._"


# -------------------- Interface --------------------
brand_col, title_col = st.columns([1, 6])
with brand_col:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=76)
    else:
        st.markdown("<div style='font-size:3.2rem;text-align:center'>🏉</div>", unsafe_allow_html=True)
with title_col:
    st.markdown('<div class="rugby-kicker">ASPTT GRAND PARIS RUGBY · CLUB DE RUGBY</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="rugby-title">Trouve ta place.<br><em>Rejoins le collectif.</em></h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="rugby-subtitle">Un assistant pour découvrir les activités rugby, trouver la bonne catégorie, connaître les lieux d’entraînement et préparer ton premier contact avec le club.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="rugby-note">🏉 <b>Assistant de démonstration</b> · Prototype indépendant fondé sur les informations publiques du club et une base FAQ structurée. '
    'Il ne remplace pas les réponses de l’équipe et ne remplace pas les informations officielles communiquées par le club.</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

col_a, col_b = st.columns([5, 1])
with col_a:
    st.markdown('<div class="rugby-faq-label">Questions fréquentes</div>', unsafe_allow_html=True)
with col_b:
    if st.button("Effacer", key="clear_chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

if not st.session_state.messages:
    cols = st.columns(2)
    for i, faq in enumerate(FAQ_SUGGESTIONS):
        with cols[i % 2]:
            if st.button(faq, key=f"faq_{i}", use_container_width=True):
                st.session_state.pending_question = faq
                st.rerun()

for message in st.session_state.messages:
    avatar = LOGO_AVATAR if message.get("role") == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

question = st.session_state.pop("pending_question", None)
user_input = st.chat_input("Pose ta question au sujet du club…")
if user_input:
    question = user_input

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=LOGO_AVATAR):
        loading = st.empty()
        loading.markdown(
            '<div class="rugby-thinking" role="status" aria-live="polite">'
            '<span class="rugby-dots"><span class="rugby-dot"></span><span class="rugby-dot"></span><span class="rugby-dot"></span></span>'
            '<span>Je recherche les informations du club…</span></div>',
            unsafe_allow_html=True,
        )
        answer = generer_reponse(question, st.session_state.messages[:-1])
        loading.empty()
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()

st.markdown(
    '<div class="rugby-footer">Les informations proviennent du site FFR du club, des pages ASPTT et de documents publics. Les horaires et tarifs doivent être confirmés auprès du club pour la saison en cours.<br>'
    '<a href="https://aspttgrandparis.ffr.fr/" target="_blank">Site officiel ASPTT Grand Paris Rugby</a> · '
    '<a href="https://monclubhouse.ffr.fr/clubs/asptt-grand-paris" target="_blank">Fiche club FFR</a> · '
    '<a href="mailto:secretariatrugbygrandparis@asptt.com">secretariatrugbygrandparis@asptt.com</a> · <a href="tel:+33663242605">06 63 24 26 05</a></div>',
    unsafe_allow_html=True,
)
