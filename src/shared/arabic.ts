/**
 * Arabic text normalisation and tokenisation.
 *
 * Arabic retrieval fails on surface variation: the same word appears with and
 * without diacritics, with alef variants (أ إ آ ا), with ta-marbuta or ha,
 * with tatweel padding, and with Arabic-Indic digits. Everything here runs
 * before indexing and before querying, so both sides agree on one surface form.
 */

const TASHKEEL = /[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]/g;
const TATWEEL = /\u0640/g;
const BIDI_AND_FORMAT = /[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF\u00AD]/g;
const ARABIC_INDIC = /[\u0660-\u0669]/g;
const EXTENDED_ARABIC_INDIC = /[\u06F0-\u06F9]/g;

/** Strip diacritics, tatweel, bidi control characters and unify letter variants. */
export function normalizeArabic(input: string): string {
  let s = input.replace(BIDI_AND_FORMAT, '');
  s = s.replace(TASHKEEL, '');
  s = s.replace(TATWEEL, '');
  s = s.replace(ARABIC_INDIC, (d) => String(d.charCodeAt(0) - 0x0660));
  s = s.replace(EXTENDED_ARABIC_INDIC, (d) => String(d.charCodeAt(0) - 0x06f0));
  s = s
    .replace(/[\u0623\u0625\u0622\u0671]/g, '\u0627') // أ إ آ ٱ -> ا
    .replace(/\u0649/g, '\u064A') // ى -> ي
    .replace(/\u0626/g, '\u064A') // ئ -> ي
    .replace(/\u0624/g, '\u0648') // ؤ -> و
    .replace(/\u0629/g, '\u0647'); // ة -> ه
  s = s
    .replace(/\u060C/g, ',')
    .replace(/\u061B/g, ';')
    .replace(/\u061F/g, '?')
    .replace(/\u06D4/g, '.');
  return s.replace(/\s+/g, ' ').trim();
}

/** Normalised tokens with punctuation removed. Keeps Arabic letters, Latin letters and digits. */
export function rawTokens(input: string): string[] {
  const normalized = normalizeArabic(input).toLowerCase();
  return normalized
    .split(/[^\p{L}\p{N}]+/u)
    .map((t) => t.trim())
    .filter((t) => t.length > 0);
}

const STOPWORDS = new Set(
  [
    // MSA function words
    'في','من','علي','الي','عن','ان','انه','انها','هذا','هذه','ذلك','تلك','التي','الذي','الذين',
    'ما','لا','لم','لن','هل','قد','كان','كانت','يكون','تكون','هو','هي','هم','هن','نحن','انا','انت',
    'كل','بعض','اي','او','ثم','حتي','بين','عند','لكن','مع','كما','بعد','قبل','حيث','فيه','فيها',
    'منه','منها','به','بها','له','لها','عليه','عليها','اذا','الا','بهذا','حول','خلال','ضد','ايضا',
    'ولكن','فقط','جدا','اكثر','اقل','تم','يتم','وقد','وهو','وهي','حين','لدي','لذلك','بشكل','عبر',
    // Egyptian colloquial question and filler words
    'ايه','ايش','ازاي','ليه','لماذا','امتي','فين','مين','كام','ممكن','عايز','عايزه','عشان','علشان',
    'برضو','كده','دي','ده','دا','مش','مو','هو','هي','يعني','طب','بقي','كويس','ازاى','علي ايه',
  ].map((w) => normalizeArabic(w)),
);

export function isStopword(token: string): boolean {
  return STOPWORDS.has(token);
}

/**
 * Light, conservative Arabic stemmer: peels one prefix and one suffix from a
 * token when what remains is still a real word (>= 3 characters). This is the
 * same family of rule set used by Arabic IR systems (Light10 style), kept small
 * on purpose: over-stemming costs precision in a short-document corpus.
 */
const PREFIXES = ['وال', 'بال', 'كال', 'فال', 'لل', 'ال'];
const SUFFIXES = ['هما', 'هم', 'هن', 'ها', 'كم', 'نا', 'ات', 'ون', 'ين', 'ان', 'يه', 'ه', 'ي', 'ك'];

export function stem(token: string): string {
  let t = token;
  if (t.length > 4) {
    for (const p of PREFIXES) {
      if (t.startsWith(p) && t.length - p.length >= 3) {
        t = t.slice(p.length);
        break;
      }
    }
  }
  if (t.length > 4) {
    for (const s of SUFFIXES) {
      if (t.endsWith(s) && t.length - s.length >= 3) {
        t = t.slice(0, t.length - s.length);
        break;
      }
    }
  }
  return t;
}

/** Tokens used for BM25 and rerank features: normalised, stopword-free, lightly stemmed. */
export function tokenize(input: string): string[] {
  const out: string[] = [];
  for (const t of rawTokens(input)) {
    if (t.length < 2) continue;
    if (isStopword(t)) continue;
    out.push(stem(t));
  }
  return out;
}

/** Unstemmed tokens, used for exact-phrase and coverage features in the reranker. */
export function surfaceTokens(input: string): string[] {
  return rawTokens(input).filter((t) => t.length >= 2 && !isStopword(t));
}

/** True when `needle` occurs in `haystack` ignoring diacritics and letter variants. */
export function containsNormalized(haystack: string, needle: string): boolean {
  const h = normalizeArabic(haystack).toLowerCase();
  const n = normalizeArabic(needle).toLowerCase();
  if (!n) return false;
  return h.includes(n);
}

export const ARABIC_STOPWORD_COUNT = STOPWORDS.size;
