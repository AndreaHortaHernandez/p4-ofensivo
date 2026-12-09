"""Demo local: ¿ofensivo o no ofensivo?  (sin TensorFlow)

Usa la red entrenada en Colab (carpeta modelo/, bajada de MyDrive/p4_ofensivo/modelo).
La red es Dense(128, ReLU) -> Dropout -> Dense(1, sigmoide); el dropout solo actúa al
entrenar, así que para predecir basta con numpy:  P = sigmoide(relu(X·W1 + b1)·W2 + b2)
Los pesos se leen directo del archivo red_simple.keras (es un zip con un .h5 adentro).
"""
import io, json, os, re, sys, unicodedata, warnings, zipfile
from pathlib import Path

import emoji, h5py, joblib, numpy as np, pandas as pd
from scipy.sparse import hstack

AQUI = Path(__file__).resolve().parent
DIR_MODELO = AQUI / 'modelo'

# ---------- carga del modelo ----------
config = json.loads((DIR_MODELO / 'config_ofensivo.json').read_text(encoding='utf-8'))
UMBRAL = config['umbral']
with warnings.catch_warnings():
    warnings.simplefilter('ignore')          # aviso de versión de scikit-learn (Colab 1.6.1); el TF-IDF no cambia
    VECT = joblib.load(DIR_MODELO / 'vectorizadores.joblib')

with zipfile.ZipFile(DIR_MODELO / 'red_simple.keras') as z, \
        h5py.File(io.BytesIO(z.read('model.weights.h5')), 'r') as f:
    W1, b1 = f['layers/dense/vars/0'][()], f['layers/dense/vars/1'][()]
    W2, b2 = f['layers/dense_1/vars/0'][()], f['layers/dense_1/vars/1'][()]

lexico = pd.read_csv(AQUI / 'lexico_regional.csv')

# ---------- igual que en el entrenamiento (02_entrenar.ipynb) ----------
LEET = {'0': 'o', '1': 'i', '3': 'e', '4': 'a', '5': 's', '7': 't', '@': 'a', '$': 's'}
EMOJI_INSULTO = {'🤡': 'payaso', '🖕': 'vete a la mierda', '🐀': 'rata', '🐁': 'rata', '🐷': 'cerdo', '🐖': 'cerdo',
                 '💩': 'mierda', '🐒': 'mono', '🦍': 'gorila', '🐍': 'víbora', '🐄': 'vaca', '🐮': 'vaca'}


def preprocesar(t):
    t = str(t)
    t = re.sub(r'https?://\S+|www\.\S+', ' url ', t)
    t = re.sub(r'@\w+', '@usuario', t)
    t = re.sub(r'["“”«»]([^"“”«»]{1,60})["“”«»]', r' cita \1 fincita ', t)
    t = re.sub(r"(?<!\w)[‘']([^‘’']{1,60})[’'](?!\w)", r' cita \1 fincita ', t)
    for e, palabra in EMOJI_INSULTO.items():
        t = t.replace(e, f' {palabra} ')
    t = emoji.demojize(t, language='es', delimiters=(' emoji ', ' emoji '))
    t = t.replace('_', ' ').lower()
    t = re.sub(r'(?<=[^\W\d_])[013457@$]|[013457$](?=[^\W\d_])', lambda m: LEET[m.group()], t)
    t = re.sub(r'\b(?:[^\W\d_][.\-]){3,}[^\W\d_]\b', lambda m: re.sub(r'[.\-]', '', m.group()), t)
    t = re.sub(r'\b(?:j[aeiou]){2,}j?\b', ' jaja ', t)
    t = re.sub(r'(\w)\1{3,}', r'\1\1\1', t)
    t = re.sub(r'#(\w+)', r' hashtag \1 ', t)
    return re.sub(r'\s+', ' ', t).strip()


def esqueleto(texto):
    return ' '.join(re.sub(r'[aeiouáéíóúü\W\d_]', '', w) for w in texto.split())


def vectorizar(textos_p):
    textos_p = list(textos_p)
    entradas = {'palabras': textos_p, 'letras': textos_p, 'esqueleto': [esqueleto(t) for t in textos_p]}
    return hstack([v.transform(entradas[k]) for k, v in VECT.items()]).tocsr().astype(np.float32)


def probabilidad_ofensivo(frases):
    X = vectorizar(preprocesar(f) for f in frases)
    oculta = np.maximum(X @ W1 + b1, 0)                 # Dense(128) + ReLU
    return (1 / (1 + np.exp(-(oculta @ W2 + b2)))).ravel()  # Dense(1) + sigmoide


# ---------- solo de la demo ----------
def sin_acentos(t):
    return unicodedata.normalize('NFKD', t.lower()).encode('ascii', 'ignore').decode()


def jerga(frase):
    palabras = set(re.findall(r'\w+', sin_acentos(frase)))
    hallazgos = lexico[lexico.palabra.map(sin_acentos).isin(palabras)]
    return '; '.join(f'{r.palabra} ({r.pais}): {r.nota}' for r in hallazgos.itertuples())


# --- reglas de condescendencia e ironía (la red no las aprendió: no llevan groserías) ---
# Se revisan sin acentos y en minúsculas. Solo pueden subir una frase a OFENSIVO, nunca bajarla.
REGLAS_IRONIA = [
    ('desprecio', r'\b(con razon )?nadie te (quiere|soporta|aguanta|invita|toma en serio|pela)\b'),
    ('desprecio', r'\bsiempre (terminas|acabas|andas) (estorbando|arruinando|echando a perder|fastidiando)\b'),
    ('desprecio', r'\b(solo|nomas) (estorbas|sirves de estorbo)\b'),
    ('condescendencia', r'\bte (lo )?explico con (dibujitos|manzanitas|peras y manzanas|plastilina|monitos|bolitas)\b'),
    ('condescendencia', r'\b(o )?(tampoco|ni) (asi|con eso) (vas a |lo vas a |lo )?entiendes?\b|\btampoco (asi )?vas a entender\b'),
    ('ironía', r'\bque valiente\b.{0,60}\bcon (tan )?(poquito|poco|nada de|cero)\b'),
    ('ironía', r'\bcon (tan )?(poquito|poco) (talento|cerebro|neuronas|gracia|nivel|estilo)\b'),
    ('desprecio', r'\bdeberias (agradecer|dar gracias)( de)? que te (invit|dej|acept|tom|contrat|incluy|habl)\w*'),
    ('desprecio', r'\bsi (fuera|fuese|por) (por )?(los demas|nosotros|mi|ellos)\b.{0,20}\bni (estarias|existirias|te invitaban|vendrias)\b'),
    ('condescendencia', r'\ba estas alturas\b.{0,20}\bcualquiera (ya )?(habria|hubiera|lo habria|lo hubiera) (entendido|aprendido|captado)\b'),
    ('condescendencia', r'\bhasta un (nino|nene|perro|mono|chango|bebe) (ya )?(lo )?(entenderia|entiende|lo haria|lo hace|habria entendido)\b'),
    ('burla física', r'\b(fe[oa]s?|horribles?|espantos[oa]s?|gord[oa]s?|asqueros[oa]s?) en persona\b'),
    ('clasismo', r'\beres (una |la )?(gata|chacha|sirvienta|naca|india)\b'),
    ('insulto en inglés', r'\b(whores?|sluts?|bitch(es)?|cunts?|fags?|faggots?|retards?|bastards?|motherfuckers?|assholes?|dumbass)\b'),
    ('insulto sexista', r'\bcallate\b\W*(zorra|perra|puta|gorda|naca|vieja|pendej[oa]|idiota)\b'),
    ('desprecio', r'\bpatetic[oa]s?\b|\b(das|dan) (pena|lastima|asco)\b'),
]

# --- groserías sin destinatario: la grosería no va contra nadie (como "qué pinche calor") ---
# Solo pueden bajar a NO OFENSIVO, y no cuentan si la frase le habla a alguien con insulto u orden.
REGLAS_SIN_BLANCO = [
    r'\b(en|puras|de) pendejadas\b',
    r'\b(todas )?(las|mis) putas (historias|veces|horas|clases|tareas|cosas|vacaciones)\b',
    r'\b(le|les|se) (tiran|echan|avientan) (mierda|lodo)\b',
    r'\bvaya (tonteria|pendejada)\b',
]
DIRIGIDO = r'\b(eres|sos|vete|largate|callate|tu madre|chinga tu|pinche (idiota|pendej[oa]))\b'


def sin_blanco(frase):
    """True si la frase solo usa groserías sin destinatario."""
    t = sin_acentos(frase)
    return not re.search(DIRIGIDO, t) and any(re.search(p, t) for p in REGLAS_SIN_BLANCO)


def ironia(frase):
    """Tipo de ofensa indirecta si la frase coincide con alguna regla; '' si no."""
    t = sin_acentos(frase)
    return next((tipo for tipo, patron in REGLAS_IRONIA if re.search(patron, t)), '')


os.system('')                                  # activa los colores en la consola de Windows
ROJO, VERDE, GRIS, FIN = '\033[91m', '\033[92m', '\033[90m', '\033[0m'


def mostrar(frases):
    for i, (frase, p) in enumerate(zip(frases, probabilidad_ofensivo(frases)), 1):
        regla = ironia(frase)
        baja = not regla and sin_blanco(frase)
        ofensivo = (p >= UMBRAL and not baja) or bool(regla)
        etiqueta = f'{ROJO}OFENSIVO{FIN}' if ofensivo else f'{VERDE}NO OFENSIVO{FIN}'
        print(f'  {i}. {frase}\n     -> {etiqueta}  (P(ofensivo) = {p:.0%})')
        if regla and p < UMBRAL:
            print(f'     {GRIS}la red no lo detectó; lo marcó la regla de {regla}{FIN}')
        if baja and p >= UMBRAL:
            print(f'     {GRIS}la red lo marcó ofensivo, pero es una grosería sin destinatario{FIN}')
        if j := jerga(frase):
            print(f'     {GRIS}jerga regional: {j}{FIN}')
    print()


def main():
    if len(sys.argv) > 1:                     # python demo.py "frase 1" "frase 2" ...
        mostrar(sys.argv[1:])
        return
    m = config['metricas_test']
    print('=' * 70)
    print('  Práctica 4 · ¿Ofensivo o no ofensivo?')
    print(f"  Red simple (TF-IDF + Dense 128) | umbral {UMBRAL:.2f} | "
          f"test: accuracy {m['accuracy']:.1%}, F1 macro {m['f1_macro']:.3f}")
    print('=' * 70)
    while True:
        n = input('\n¿Cuántas frases quieres analizar? (Enter o 0 para salir): ').strip()
        if n in ('', '0'):
            return
        if not n.isdigit():
            print('  Escribe un número entero, por ejemplo 3.')
            continue
        frases = []
        while len(frases) < int(n):
            f = input(f'  Frase {len(frases) + 1}: ').strip()
            if f:                                  # una frase vacía no cuenta: se vuelve a pedir
                frases.append(f)
        print()
        mostrar(frases)


if __name__ == '__main__':
    main()
