# Explicación: `11_asociacion_semantica.ipynb`

Notebook de asociación semántica entre títulos académicos de docentes y Núcleos Básicos de Conocimiento (NBC) usando la taxonomía oficial del SNIES (55 NBC + clasificación CINE F-2013).

---

## Celda: NORMALIZACION + CONSTRUCCION DE INDICES

### 1. Stopwords

```python
STOPWORDS = {'de', 'la', 'el', 'en', ...}
```
Lista de palabras vacías en español e inglés que se eliminan durante la normalización, ya que no aportan información semántica (artículos, preposiciones).

### 2. Funciones de normalización

**`remove_accents`**: elimina tildes pero preserva la `ñ` — la convierte temporalmente a `\x00` para que `unicodedata.normalize('NFD')` no la afecte.

**`normalize`**: pipeline completo sobre un texto:
1. Lowercase + strip
2. Quitar tildes
3. Reemplazar todo lo que no sea `a-z0-9` con espacio
4. Colapsar espacios múltiples
5. Eliminar stopwords y palabras de 1 carácter

Resultado: `"Ingeniería de Sistemas"` → `"ingenieria sistemas"`

### 3. Índice Stage 1 — match exacto por conjunto de tokens

Los programas SNIES se normalizan y sus tokens se convierten en `frozenset` (sin orden). Luego se construye `PROGRAM_INDEX_EXACT`:

- Para cada combinación única de tokens, cuenta cuántos programas de cada NBC tienen ese mismo nombre.
- Solo conserva los NBCs que representan al menos el 40% (`STAGE1_MIN_SHARE`) de los programas con ese nombre.

**Por qué:** si `"ingenieria sistemas"` aparece 100 veces en el SNIES — 95 en *Sistemas* y 5 en *Eléctrica* — el índice solo conserva *Sistemas*. Evita que clasificaciones atípicas de pocas IES contaminen el resultado.

### 4. Perfiles TF-IDF por NBC (Stage 2)

Construye un "perfil de vocabulario" por cada NBC:

- **`NBC_PROFILES`**: contador de tokens de todos sus programas
- **`NBC_TF`**: TF normalizado → `token / total_tokens_del_NBC` (qué tan característico es un token dentro del NBC)
- **`IDF`**: IDF clásico sobre los 55 NBCs → tokens que aparecen en muchos NBCs (`ciencias`, `ingenieria`) tienen IDF bajo; tokens raros (`biomedica`, `geomatica`) tienen IDF alto y discriminan mejor

### 5. Reglas por NBC

```python
NBC_RULES: dict[str, str] = {}   # vacío
DEFAULT_RULE = 'opcional'
```
Las reglas heredadas del CSV original se descartaron porque venían de un mapeo fuzzy impreciso. Por defecto todos los NBCs son `opcional` (se asigna si el docente tiene cualquier título que coincida, sin importar el nivel).

**En resumen:** esta celda prepara las tres estructuras de búsqueda que los stages posteriores van a consultar — el índice exacto por tokens, los perfiles TF-IDF por NBC, y la política de reglas. Sin esta celda, el clasificador en cascada no tiene datos sobre qué buscar ni cómo ponderar.

---

## Celda: CLASIFICADOR EN CASCADA (Stage 1 + Stage 2)

Contiene 4 funciones que trabajan en secuencia para clasificar un título académico en uno o más NBCs.

### `stage1_match` — Match exacto por tokens

```python
return PROGRAM_INDEX_EXACT.get(title_tokens, set())
```

Busca si el conjunto de tokens del título existe **idéntico** en el índice construido en la celda anterior. Es la búsqueda más rápida y precisa.

- `"ingenieria sistemas"` → frozenset exacto → devuelve `{"Ingeniería De Sistemas..."}` ✓
- Si no hay coincidencia exacta, devuelve `set()` y el pipeline avanza al siguiente stage.

### `stage1_5_match` — Match parcial por Jaccard

Para títulos que no tuvieron match exacto. Calcula qué tan parecido es el título a los programas SNIES usando el índice de Jaccard:

```
Jaccard = |intersección| / |unión|   →  mínimo 0.65
```

Además requiere al menos 2 tokens compartidos (`min_shared=2`).

**La clave — score ponderado por evidencia múltiple:**
```python
scores = {nbc: max(js) * log(1 + len(js)) ...}
```
Un NBC gana puntos extra si *varios* programas suyos confirman el match, no solo uno. Esto evita que `"auditoria sistemas"` vaya a Contaduría por un solo programa raro, cuando Sistemas tiene 10 programas similares.

- Devuelve **máximo 3 NBCs** cuyo score sea al menos el 85% del top.

### `stage2_match` — Scoring TF-IDF

Para títulos que tampoco pasaron por Jaccard. Calcula:

```
score(título, NBC) = Σ TF(token, NBC) × IDF(token)
```

**Gate discriminativo** — antes de calcular el score, exige que el NBC contenga el token de **mayor IDF** del título (el más informativo). Esto previene falsos positivos como:

> `"ciencias agrarias"` → Física ← porque "ciencias" tiene TF alto en Física, aunque "agrarias" no aparezca ahí en absoluto.

A diferencia de Stage 1.5, aquí devuelve **solo el top-1** porque TF-IDF es el stage menos confiable y propagar multi-label aumentaría los falsos positivos.

### `classify_title` — Función orquestadora

```python
@lru_cache(maxsize=8192)
def classify_title(title_str: str) -> tuple:
```

Ejecuta la cascada en orden y retorna en cuanto algún stage resuelve:

| Paso | Stage | Resultado si resuelve |
|------|-------|-----------------------|
| 1 | `stage1_match` | `('programa_canonico', nbcs)` |
| 2 | `stage1_5_match` | `('programa_jaccard', nbcs)` |
| 3 | `stage2_match` | `('tfidf', nbcs)` |
| — | sin resultado | `('sin_match', frozenset())` |

El decorador `@lru_cache` memoiza los resultados — como los 4,942 registros tienen solo ~1,500-2,000 títulos únicos, evita recalcular el mismo título varias veces.

**Resultado en los tests de sanidad:**
- 42% se resuelven en Stage 1 (match exacto)
- 32% en Stage 1.5 (Jaccard)
- 25% en Stage 2 (TF-IDF)
- Solo 0.6% sin match — prácticamente cobertura total.

---

## Celda: MOTOR DE ASOCIACION POR DOCENTE (con reglas pluggables)

Esta celda resuelve un problema distinto al clasificador: ya sabemos a qué NBC apunta cada título individualmente, pero un docente tiene **varios títulos**. ¿Cómo consolidar eso en una lista final de NBCs por docente?

### `aplicar_regla` — Política de asignación por nivel

```python
def aplicar_regla(nbc, en_pregrado, en_posgrado, regla=None) -> bool:
```

Decide si un NBC se le asigna al docente según si tiene títulos en pregrado, posgrado, o ambos:

| Regla | Condición |
|-------|-----------|
| `obligatoria` | Debe tener títulos en pregrado **Y** posgrado |
| `opcional` (default) | Basta con tener un título en **cualquier** nivel |

Como `NBC_RULES` está vacío, todos los NBCs usan `opcional`. La función existe para que en el futuro se pueda cambiar la política sin tocar el matcher.

### `asignar_nbcs_docente` — Votación ponderada

Esta es la función central. Recibe todos los registros de formación de un docente `(nivel, título)` y devuelve la lista final de NBCs.

**El mecanismo — votación fraccionaria:**

Cada título aporta **1 voto**, repartido equitativamente entre los NBCs que le fueron asignados:

```python
peso = 1.0 / len(nbcs)   # si el título apuntó a 3 NBCs, cada uno recibe 0.33
pesos[nbc] += peso
```

Esto penaliza automáticamente los NBCs que solo aparecen como "empate ambiguo" en un título con múltiples candidatos, versus NBCs que múltiples títulos confirman de forma directa.

**Filtro por umbral de votación (`VOTO_MIN_RATIO = 0.40`):**

```python
umbral = top_peso * VOTO_MIN_RATIO
candidatos = {nbc for nbc, w in pesos.items() if w >= umbral}
```

Un NBC debe acumular al menos el 40% de los votos del NBC más votado para sobrevivir. Ejemplo:

```
Educación      → 2.0 votos  (top)
Sistemas       → 1.5 votos  → 1.5/2.0 = 75% ≥ 40% ✓ sobrevive
Contaduría     → 0.3 votos  → 0.3/2.0 = 15% < 40% ✗ se descarta
```

Finalmente aplica `aplicar_regla` sobre los candidatos que pasaron el umbral.

### Ejecución sobre todos los docentes

```python
for doc_id, group in df.groupby('documento_docente'):
    records = list(zip(group['nivel_formacion'], group['titulo_estandarizado']))
    nbcs = asignar_nbcs_docente(records)
```

Itera sobre los 1,806 docentes, agrupa sus registros de formación y les asigna NBCs. También recopila por qué stage se resolvió cada título (`docente_stages`) para diagnóstico posterior.

**Resultado:**
- 99.9% de docentes quedan con al menos 1 NBC asignado
- El único sin NBC es un docente con título `nan` (dato faltante)
- La distribución más común es 1-2 NBCs por docente, lo cual es coherente con perfiles académicos reales

---

## Celda: AGREGAR RESULTADOS AL DATASET (formato JSON array)

Esta celda toma los NBCs ya asignados por docente y los **materializa como columnas nuevas en el DataFrame**, produciendo tres representaciones distintas del mismo resultado.

### `NBC_META` — Lookup de metadatos

```python
NBC_META[row['nbc_nombre']] = {
    'id_nbc': ..., 'area': ..., 'cine_amplio': ...
}
```

Construye un diccionario de consulta rápida `nombre_nbc → metadatos` desde `nbc_catalogo.csv`. Permite enriquecer cada NBC asignado con su ID numérico, área de conocimiento y clasificación CINE F-2013.

### `get_scores` — Reconstrucción de scores por docente

Recorre los títulos del docente y recupera el score de confianza de cada NBC desde el clasificador (ya memoizado en `lru_cache`):

| Stage | Score asignado |
|-------|---------------|
| `programa_canonico` | 100.0 (match exacto) |
| `tfidf` | score numérico del TF-IDF |
| Sin score previo | 0.0 como fallback |

### Tres funciones de serialización

Cada una produce una columna diferente para distintos casos de uso:

**`serializar_simple`** → columna `nucleos_conocimiento`
```json
["Educación", "Ingeniería Mecánica Y Afines"]
```
Lista limpia de nombres NBC. Útil para filtros y búsquedas rápidas downstream.

**`serializar_detalle`** → columna `nucleos_conocimiento_detalle`
```json
[{"nbc": "Educación", "id_nbc": 5, "area": "Ciencias De La Educación",
  "cine_amplio": "...", "score": 100.0}]
```
Versión enriquecida con todos los metadatos y el score de confianza. Útil para análisis, auditoría y visualizaciones.

**`serializar_areas`** → columna `areas_conocimiento`
```json
["Ciencias De La Educación", "Ingeniería, Arquitectura..."]
```
Solo las áreas, deduplicadas y en orden de aparición (`dict.fromkeys` preserva orden sin repetir). Útil para agrupaciones y reportes por área.

### Aplicación al DataFrame

```python
df['nucleos_conocimiento']         = df['documento_docente'].apply(serializar_simple)
df['nucleos_conocimiento_detalle'] = df['documento_docente'].apply(serializar_detalle)
df['areas_conocimiento']           = df['documento_docente'].apply(serializar_areas)
```

Las tres columnas se agregan en una sola pasada por docente. Como el mismo `doc_id` se repite en múltiples filas (un registro por título), **todos los registros del mismo docente reciben los mismos NBCs** — la asignación es a nivel docente, no a nivel título.

**Resultado:** cobertura del 100% de los 4,942 registros, con el único docente sin NBC siendo aquel con título `nan` detectado antes.

---

## Celda: VERIFICACION DE CALIDAD

Es una celda de **diagnóstico y auditoría** — no modifica datos, solo inspecciona la calidad del resultado desde cinco ángulos distintos.

### 1. Distribución por stage de resolución

```
programa_canonico : 2084 (42.2%)
programa_jaccard  : 1587 (32.1%)
tfidf             : 1234 (25.0%)
sin_match         :   31 (0.6%)
none              :    6 (0.1%)
```

Muestra qué tan "fáciles" fueron los títulos. Un buen pipeline tiene la mayoría en Stage 1 (match exacto), y lo que cae en TF-IDF debería ser minoría. Aquí el 74% se resuelve con matching directo o Jaccard, lo cual indica que el corpus SNIES cubre bien los títulos del dataset.

### 2. Cobertura del catálogo NBC

Verifica cuántos de los 55 NBCs del catálogo oficial recibieron al menos una asignación. Los 3 NBCs huérfanos:

- `Ingeniería Agroindustrial, Alimentos Y Afines`
- `Nutrición Y Dietética`
- `Optometría, Otros Programas De Ciencias De La Salud`

No es un error del pipeline — simplemente ningún docente del dataset tiene formación en esas áreas.

### 3. Spot-check de docentes con multiformación

Muestra casos reales de docentes con 3 o más títulos, junto con el stage que resolvió cada uno. Permite validar manualmente que la lógica tiene sentido. Por ejemplo:

```
Docente 265313 -> ['Educación', 'Ingeniería Mecánica Y Afines']
  [Pregrado       ] [programa_canonico] ingenieria mecanica
  [Maestria       ] [programa_canonico] ingenieria mecanica
  [Especialización] [programa_jaccard ] educacion nuevas tecnologias
```

Coherente: ingeniero mecánico que hizo una especialización en educación → dos NBCs correctos.

### 4. NBCs con regla obligatoria

```
--- NBCs con regla OBLIGATORIA (heredados del CSV original) ---
(vacío)
```

Confirma que `NBC_RULES` está vacío y ningún NBC tiene restricción de nivel. Es una verificación de que la decisión de descartar las reglas heredadas se aplicó correctamente.

### 5. Spot-check de docentes SIN NBC

```
Total sin NBC: 1

  Docente 273795:
    [Maestria] [none] nan
```

Solo un docente quedó sin NBC, y la razón es obvia: su título es `nan` (dato faltante en el CSV original). No es un fallo del clasificador sino un problema en los datos de entrada — el pipeline lo maneja limpiamente devolviendo `('none', frozenset())`.

**En resumen:** esta celda cierra el loop de confianza del pipeline — valida que los stages funcionan en proporción esperada, que no hay NBCs perdidos por error, y que los únicos casos sin asignación son explicables por datos faltantes, no por fallos del modelo.
