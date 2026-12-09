# Práctica 4 · Ofensivo / No ofensivo

Clasificador de comentarios en **español latinoamericano**: dice si un texto es ofensivo (insultos, racismo, clasismo, sexismo, homofobia, xenofobia, capacitismo, gordofobia, amenazas…) o no.

Todo corre en **Google Colab**; nada en la computadora local.

## Cómo correrlo

Abre cada notebook con su botón y dale **Entorno de ejecución → Ejecutar todas**. La carpeta `datos/` se baja sola de este repositorio; el dataset y la red se guardan en tu Drive (`MyDrive/p4_ofensivo/`), así que acepta el permiso de Drive cuando lo pida.

| Paso | Notebook | Tiempo |
|---|---|---|
| 1 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AndreaHortaHernandez/p4-ofensivo/blob/main/01_dataset.ipynb) `01_dataset.ipynb`: arma el dataset de ~100,000 ejemplos | ~5 min |
| 2 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AndreaHortaHernandez/p4-ofensivo/blob/main/02_entrenar.ipynb) `02_entrenar.ipynb`: entrena la red simple y la evalúa | unos minutos |
| 3 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AndreaHortaHernandez/p4-ofensivo/blob/main/03_demo.ipynb) `03_demo.ipynb`: demo para el profe, pregunta cuántas frases analizar, las pide y responde **ofensivo** o **no ofensivo** | segundos |

Ninguno necesita GPU.

### Demo en la computadora (sin TensorFlow)

`demo_local/probar_demo.bat` corre la misma demo en Windows con doble clic. Antes, baja la carpeta `MyDrive/p4_ofensivo/modelo/` de Drive y ponla en `demo_local/modelo/` (no está en el repositorio porque pesa 146 MB). La red se calcula con numpy a partir de los pesos de `red_simple.keras`, así que solo necesita `emoji`, `h5py`, `scikit-learn`, `scipy` y `pandas`.

## Modelo: red neuronal simple

```
texto → preprocesar → TF-IDF (palabras + letras + esqueleto) → Dense(128, ReLU) → Dropout(0.5) → Dense(1, sigmoide)
```

Una sola capa oculta, entrenada con entropía cruzada binaria y Adam, con *early stopping* en validación. Para **cualquier frase** la salida es una de dos clases: **ofensivo** si P(ofensivo) ≥ umbral, si no **no ofensivo**. El umbral se elige en validación (entre 0.30 y 0.70).

**Groserías disfrazadas** (`p*ndejo`, `pndjo`, `p3ndejo`, `pende**`, `p.e.n.d.e.j.o`):
- el preprocesamiento regresa el leetspeak a letras (`p3ndej0` → `pendejo`, `put@` → `puta`) y junta letras separadas;
- la entrada incluye n-gramas de letras y el *esqueleto* de consonantes (`pendejo`, `pndjo`, `p*ndejo` → `pndj`);
- en train se agregan copias con palabras disfrazadas al azar (vocales con `*`, sin vocales, final tapado).

**Emojis:** los que casi siempre son insulto se cambian por su palabra (🤡 → *payaso*, 🖕 → *vete a la mierda*, 🐀 → *rata*); los demás se pasan a texto en español.

**Frases de contraste (solo train):** groserías sin destinatario (*qué pinche tráfico*), jerga entre amigos y emojis amistosos como **no ofensivo**, contra la misma grosería dirigida a alguien (*eres un pinche idiota*) y emojis de insulto como **ofensivo**. Pesan 3x en la pérdida.

## Datos

| Fuente | Ejemplos | Origen |
|---|---|---|
| UBA, *contextualized hate speech* | 56,869 | Comentarios reales de Argentina, anotados por personas |
| HOMO-MEX 2024 | 7,000 | Tweets reales de México (LGBTfobia) |
| TextDetox (es) | ~3-4 mil | Toxicidad general; se quitan los textos de España |
| DignityAI-Racismo-LATAM | ~2,800 | Sintético (racismo sutil de 5 países), solo en train |
| Ciberacoso Colombia (FelipeGuerra) | ~4,800 | Comentarios reales de Colombia anotados por personas |
| ToxiGen + TextDetox en español (malexandersalazar) | ~24,000 | Traducido: ofensa sin groserías (estereotipos) y menciones neutrales de grupos; solo en train |
| HateCheck español | ~3,700 | Frases de prueba: citar o criticar el odio, negaciones, faltas de ortografía; solo en train |
| `datos/semillas.csv` + plantillas | ~1,000 | Escritos a mano: jerga por país, menciones neutrales y ataques a grupos; solo en train |

- **Test** solo con datos reales anotados por personas.
- **Español de España:** se quitan de las fuentes mixtas los textos con marcas como *vosotros, os, gilipollas, guay o mola*.
- **Jerga regional:** *marica* (Colombia y Venezuela), *wey* (México), *boludo* (Argentina) y *weón* (Chile) se usan entre amigos. Hay ejemplos amistosos de cada una para que el modelo no las marque siempre como ofensivas. `datos/lexico_regional.csv` documenta esas palabras y la demo las señala.
- **Emojis:** se convierten a texto en español (🤡 → *cara de payaso*) para que el modelo los entienda.

## Etiquetas corregidas

La UBA solo marca discurso de odio contra grupos, HOMO-MEX solo LGBTfobia y el dataset de Colombia ciberacoso. Por eso muchos **insultos directos a una persona** (*sos un pelotudo*, *ese puto gordo*, *es un completo imbécil*) venían como "no ofensivo". La función `insulto_dirigido` de `01_dataset.ipynb` los encuentra y los pasa a **ofensivo** en train, val y test (~3,300 comentarios). No cuenta groserías sin destinatario, intensificadores (*qué malparido calor*), animales o cosas, primera persona, negaciones, texto entre comillas ni el uso reapropiado de *joto/puto*. Se probó con 52 frases y revisando muestras al azar de cada fuente.

## Definición usada

**Ofensivo:** atacar o despreciar a una persona o a un grupo.

**No ofensivo:**
- groserías sin destinatario (*qué pinche frío*);
- jerga entre amigos;
- críticas respetuosas;
- hablar *sobre* la discriminación.
