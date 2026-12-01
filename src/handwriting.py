"""Extract ink centerlines and compose SVG pen paths."""

import argparse
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy import ndimage


def cargar_foto(ruta, giro=0):
    foto = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if foto is None:
        raise ValueError(f"Cannot read image {ruta}")
    return np.ascontiguousarray(np.rot90(foto, giro // 90))


def rectificar(foto, esquinas):
    puntos = np.asarray(esquinas, dtype=np.float32).reshape(4, 2)
    si, sd, id_, ii = puntos
    ancho = round((math.dist(si, sd) + math.dist(ii, id_)) / 2)
    alto = round((math.dist(si, ii) + math.dist(sd, id_)) / 2)
    if (min(ancho, alto) < 8 or not cv2.isContourConvex(puntos)
            or np.any(puntos < 0) or np.any(puntos >= np.array(foto.shape[1::-1]))):
        raise ValueError("Select valid corners in order: top left, top right, bottom right, bottom left")
    destino = np.float32([[0, 0], [ancho - 1, 0], [ancho - 1, alto - 1], [0, alto - 1]])
    return cv2.warpPerspective(foto, cv2.getPerspectiveTransform(puntos, destino), (ancho, alto))


def recortar(imagen, zona):
    x, y, ancho, alto = zona
    if min(x, y) < 0 or min(ancho, alto) < 1 or x + ancho > imagen.shape[1] or y + alto > imagen.shape[0]:
        raise ValueError(f"Crop outside the image: {zona}")
    return imagen[y:y + alto, x:x + ancho]


def fuerza_tinta(foto):
    rojo_y_verde = foto[:, :, [2, 1]].copy()
    disco = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    fondo = cv2.morphologyEx(rojo_y_verde, cv2.MORPH_CLOSE, disco)
    caida = (fondo.astype(np.int16) - rojo_y_verde).astype(np.float32)
    rojo, verde = caida[:, :, 0], caida[:, :, 1]
    contraste = np.clip(0.75 * rojo + 0.25 * verde - 0.65 * np.maximum(verde - rojo, 0), 0, 255).astype(np.uint8)
    alto, ancho = contraste.shape
    cuadricula = np.zeros_like(contraste)
    for angulo in (-4, -2, 0, 2, 4):
        giro = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1)
        imagen = cv2.warpAffine(contraste, giro, (ancho, alto)) if angulo else contraste
        guia = np.maximum(ndimage.median_filter(imagen, size=(1, 43)), ndimage.median_filter(imagen, size=(43, 1)))
        if angulo:
            guia = cv2.warpAffine(guia, cv2.invertAffineTransform(giro), (ancho, alto))
        cuadricula = np.maximum(cuadricula, guia)
    return cv2.subtract(contraste, cuadricula)


def umbral_tinta(fuerza, contraste):
    tinta = (fuerza >= contraste).astype(np.uint8)
    vecindad = cv2.dilate(tinta, np.ones((3, 3), np.uint8))
    mascara = (tinta | (vecindad & (fuerza >= contraste - 6))).astype(np.uint8)
    _, componentes, datos, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    conservar = datos[:, cv2.CC_STAT_AREA] >= 3
    conservar[0] = False
    return conservar[componentes]


def mascara_tinta(foto, contraste=20):
    return umbral_tinta(fuerza_tinta(foto), contraste)


def adelgazar(mascara):
    """Zhang–Suen thinning with a fixed empty border."""
    imagen = np.pad(mascara.astype(np.uint8), 1)
    centro = imagen[1:-1, 1:-1]
    vecinos = [imagen[:-2, 1:-1], imagen[:-2, 2:], imagen[1:-1, 2:], imagen[2:, 2:],
               imagen[2:, 1:-1], imagen[2:, :-2], imagen[1:-1, :-2], imagen[:-2, :-2]]
    norte, _, este, _, sur, _, oeste, _ = vecinos
    while True:
        cambios = 0
        for primero, segundo in (((norte, este, sur), (este, sur, oeste)),
                                  ((norte, este, oeste), (norte, sur, oeste))):
            cantidad = sum(vecinos)
            transiciones = sum((1 - a) * b for a, b in zip(vecinos, vecinos[1:] + vecinos[:1]))
            borrar = (centro == 1) & (cantidad >= 2) & (cantidad <= 6) & (transiciones == 1)
            a, b, c = primero
            d, e, f = segundo
            borrar &= (a * b * c == 0) & (d * e * f == 0)
            cambios += int(borrar.sum())
            centro[borrar] = 0
        if not cambios:
            return centro.astype(bool)


def caminos(mascara):
    pixeles = set(zip(*np.where(adelgazar(mascara))))
    adyacentes = {p: set() for p in pixeles}
    for y, x in sorted(pixeles):
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            q = y + dy, x + dx
            if q in pixeles and not (dy and dx and ({(y + dy, x), (y, x + dx)} & pixeles)):
                adyacentes[y, x].add(q)
                adyacentes[q].add((y, x))

    orden = sorted(pixeles, key=lambda p: (len(adyacentes[p]) != 1, p[1], p[0]))
    puntos_sueltos = {p for p in orden if not adyacentes[p]}
    recorridos = []
    for inicio in orden:
        if inicio in puntos_sueltos:
            recorridos.append([(inicio[1], inicio[0])])
        while adyacentes[inicio]:
            camino = [inicio]
            while adyacentes[camino[-1]]:
                y, x = actual = camino[-1]
                anterior = camino[max(0, len(camino) - 4)]
                dy, dx = y - anterior[0], x - anterior[1]
                siguiente = min(adyacentes[actual], key=lambda q: (
                    -((q[0] - y) * dy + (q[1] - x) * dx) / math.dist(actual, q), q[1], q[0]))
                adyacentes[actual].remove(siguiente)
                adyacentes[siguiente].remove(actual)
                camino.append(siguiente)
            xy = np.float32([(x, y) for y, x in camino])
            if len(xy) > 4:
                xy[1:-1] = 0.15 * xy[:-2] + 0.7 * xy[1:-1] + 0.15 * xy[2:]
                xy = cv2.approxPolyDP(xy, 0.34, False).reshape(-1, 2)
            recorridos.append(xy.tolist())
    return sorted(recorridos, key=lambda camino: (min(x for x, _ in camino), min(y for _, y in camino)))


MODOS_SUAVIZADO = ("original", "suave", "legible", "pulido")
FAMILIAS = ("A", "B", "C")
ABECEDARIO = "abcdefghijklmnñopqrstuvwxyzáéíóúü"


def suavizar_trazos(trazos, modo):
    if modo == "original":
        return trazos
    radio = {"suave": 0.10, "legible": 0.16}[modo]
    caminos = [[tuple(punto) for punto in trazo] for trazo in trazos]
    compartidos = Counter(punto for camino in caminos for punto in camino)
    salida = []
    for camino in caminos:
        nuevo = camino[:1]
        for anterior, punto, siguiente in zip(camino, camino[1:], camino[2:]):
            entrada, salida_local = math.dist(anterior, punto), math.dist(punto, siguiente)
            if compartidos[punto] > 1 or min(entrada, salida_local) < 0.04:
                nuevo.append(punto)
                continue
            hacia = tuple((b - a) / entrada for a, b in zip(anterior, punto))
            desde = tuple((b - a) / salida_local for a, b in zip(punto, siguiente))
            coseno = sum(a * b for a, b in zip(hacia, desde))
            if coseno > 0.995 or coseno < -0.5 or (coseno < 0.35 and min(entrada, salida_local) > 0.28):
                nuevo.append(punto)
                continue
            recorte = min(radio, 0.25 * entrada, 0.25 * salida_local)
            inicio = tuple(p - v * recorte for p, v in zip(punto, hacia))
            fin = tuple(p + v * recorte for p, v in zip(punto, desde))
            # Los puntos de la curva quedan dentro de la esquina y se exportan como segmentos lineales.
            for t in (0, 0.5, 1):
                nuevo.append(tuple((1 - t)**2 * a + 2 * t * (1 - t) * b + t**2 * c
                                   for a, b, c in zip(inicio, punto, fin)))
        if len(camino) > 1:
            nuevo.append(camino[-1])
        salida.append(nuevo)
    return salida


def interpolar_puntos(distancias, puntos, posiciones):
    return np.column_stack([np.interp(posiciones, distancias, eje) for eje in puntos.T])


def curvar_tramo(puntos):
    distancias = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(puntos, axis=0), axis=1))]
    largo = distancias[-1]
    if len(puntos) < 3 or largo < 0.35:
        return [(punto,) for punto in puntos[1:]]

    uniforme = np.linspace(0, largo, max(3, math.ceil(largo / 0.05) + 1))
    original = interpolar_puntos(distancias, puntos, uniforme)
    gaussiano = ndimage.gaussian_filter1d(original, 0.19 / uniforme[1], axis=0, mode="nearest")
    delta = gaussiano - original
    distancia = np.linalg.norm(delta, axis=1)
    borde = np.minimum(np.minimum(uniforme, largo - uniforme) / 0.19, 1.0)
    pulido = original + delta * (borde * np.minimum(1.0, 0.26 / np.maximum(distancia, 1e-8)))[:, None]
    nudos = interpolar_puntos(uniforme, pulido, np.linspace(0, largo, max(3, math.ceil(largo / 0.30) + 1)))
    tangentes = np.gradient(nudos, axis=0)
    if np.array_equal(nudos[0], nudos[-1]):
        tangentes[0] = tangentes[-1] = (nudos[1] - nudos[-2]) / 2
    cuerdas = np.linalg.norm(np.diff(nudos, axis=0), axis=1)
    limite = np.minimum(np.r_[cuerdas[0], cuerdas], np.r_[cuerdas, cuerdas[-1]])
    if np.array_equal(nudos[0], nudos[-1]):
        limite[0] = limite[-1] = min(cuerdas[0], cuerdas[-1])
    tangentes *= np.minimum(1.0, limite / np.maximum(np.linalg.norm(tangentes, axis=1), 1e-8))[:, None]
    return [(inicio + entrada / 3, fin - salida / 3, fin)
            for inicio, fin, entrada, salida in zip(nudos, nudos[1:], tangentes, tangentes[1:])]


def pulir_caminos(trazos):
    caminos = [[tuple(p) for i, p in enumerate(t) if i == 0 or tuple(p) != tuple(t[i-1])] for t in trazos]
    compartidos = Counter(p for camino in caminos for p in camino)
    for camino in caminos:
        nodos = np.asarray(camino, dtype=float)
        cortes = [0]
        for i, (anterior, punto, siguiente) in enumerate(zip(nodos, nodos[1:], nodos[2:]), 1):
            lados = math.dist(anterior, punto), math.dist(punto, siguiente)
            coseno = float(np.dot(punto - anterior, siguiente - punto)) / math.prod(lados)
            if compartidos[camino[i]] > 1 or coseno < -0.55 or (min(lados) > 0.32 and coseno < 0.27):
                cortes.append(i)
        cortes.append(len(camino) - 1)
        yield nodos[0], [segmento for a, b in zip(cortes, cortes[1:]) for segmento in curvar_tramo(nodos[a:b+1])]


def aplanar_bezier(inicio, segmento, tolerancia=0.02):
    control_a, control_b, fin = segmento
    cuerda = fin - inicio
    norma = float(np.dot(cuerda, cuerda))
    controles = np.asarray([control_a, control_b]) - inicio
    factor = np.clip(controles @ cuerda / norma, 0, 1) if norma else np.zeros(2)
    if np.linalg.norm(controles - factor[:, None] * cuerda, axis=1).max() <= tolerancia:
        return [fin]
    a, b, c = (inicio + control_a) / 2, (control_a + control_b) / 2, (control_b + fin) / 2
    d, e = (a + b) / 2, (b + c) / 2
    centro = (d + e) / 2
    return aplanar_bezier(inicio, (a, d, centro), tolerancia) + aplanar_bezier(centro, (e, c, fin), tolerancia)


def muestrear_pulido(trazos, tolerancia=0.02):
    for inicio, segmentos in pulir_caminos(trazos):
        puntos = [inicio]
        for tramo in segmentos:
            puntos.extend(aplanar_bezier(puntos[-1], tramo, tolerancia) if len(tramo) == 3 else tramo)
        yield puntos


def agregar_caminos(grupo, trazos):
    for trazo in trazos:
        puntos = list(trazo)
        if len(puntos) == 1:
            x, y = puntos[0]
            # Un movimiento corto deja un punto incluso en conversores que descartan recorridos de longitud cero.
            puntos.append((x + 0.08, y))
        d = "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in puntos)
        ET.SubElement(grupo, "path", {"d": d})


def agregar_curvas(grupo, trazos):
    for inicio, segmentos in pulir_caminos(trazos):
        if not segmentos:
            agregar_caminos(grupo, [[inicio]])
            continue
        instrucciones = [f"M {inicio[0]:.3f},{inicio[1]:.3f}"]
        for segmento in segmentos:
            puntos = ' '.join(f'{x:.3f},{y:.3f}' for x, y in segmento)
            instrucciones.append(('C ' if len(segmento) == 3 else 'L ') + puntos)
        ET.SubElement(grupo, 'path', {'d': ' '.join(instrucciones)})


def guardar_svg(ruta, trazos, ancho, alto, grosor=0.28, suavizado="original", solo_lineas=False):
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": f"{ancho:.3f}mm",
                              "height": f"{alto:.3f}mm", "viewBox": f"0 0 {ancho:.3f} {alto:.3f}"})
    grupo = ET.SubElement(svg, "g", {"fill": "none", "stroke": "#182845", "stroke-width": str(grosor),
                                     "stroke-linecap": "round", "stroke-linejoin": "round"})
    if suavizado == "pulido" and not solo_lineas:
        agregar_curvas(grupo, trazos)
    elif suavizado == "pulido":
        agregar_caminos(grupo, muestrear_pulido(trazos))
    else:
        agregar_caminos(grupo, suavizar_trazos(trazos, suavizado))
    escribir_xml(ruta, svg)


def escribir_xml(ruta, svg):
    ET.indent(svg)
    ruta = Path(ruta)
    if ruta.suffix.lower() != '.svg':
        raise ValueError("Output filename must end in .svg")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(svg).write(ruta, encoding="utf-8", xml_declaration=True)


def pulir_svg_existente(origen, destino, solo_lineas=False):
    if origen.resolve() == destino.resolve():
        raise ValueError("Choose an output different from the input SVG")
    raiz = ET.parse(origen).getroot()
    vista = [float(n) for n in raiz.attrib.get("viewBox", "").split()]
    grupos = list(raiz)
    medidas = [raiz.get("width", "").lower(), raiz.get("height", "").lower()]
    if (len(vista) != 4 or vista[:2] != [0, 0] or len(grupos) != 1 or not grupos[0].tag.endswith("}g")
            or any("transform" in e.attrib for e in raiz.iter()) or grupos[0].get("fill") != "none"
            or not all(medida.endswith("mm") for medida in medidas)):
        raise ValueError("Use a linear-path SVG created by this script")
    ancho, alto = vista[2:]
    if not (0 < ancho == float(medidas[0][:-2]) < math.inf and 0 < alto == float(medidas[1][:-2]) < math.inf):
        raise ValueError("SVG dimensions must be positive and match its viewBox")
    numero = r"-?(?:\d+(?:\.\d+)?|\.\d+)"
    par = rf"({numero}),({numero})"
    trazos = []
    for camino in grupos[0]:
        d = camino.get("d", "")
        if not camino.tag.endswith("}path") or not re.fullmatch(rf"\s*M\s+{par}(?:\s+L\s+{par})+\s*", d):
            raise ValueError("SVG must contain M/L paths. Use the linear original when input has curves")
        trazos.append([(float(x), float(y)) for x, y in re.findall(par, d)])
    if not trazos:
        raise ValueError("Input SVG has no paths")
    grosor = float(grupos[0].get("stroke-width", 0.28))
    if not 0 < grosor < math.inf:
        raise ValueError("SVG stroke width must be positive")
    guardar_svg(destino, trazos, ancho, alto, grosor, suavizado="pulido", solo_lineas=solo_lineas)


def guardar_png(ruta, imagen):
    ruta = Path(ruta)
    if ruta.suffix.lower() != '.png':
        raise ValueError("Mask filename must end in .png")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    correcto, buffer = cv2.imencode(".png", imagen)
    if not correcto:
        raise ValueError(f"Could not save {ruta}")
    buffer.tofile(ruta)


def muestra(mascara, base, cuadro, posicion="cualquiera", origen=None):
    trazos = caminos(mascara)
    if not trazos:
        raise ValueError("Crop contains no ink. Adjust crop or contrast.")
    izquierda = min(x for trazo in trazos for x, _ in trazo)
    escalados = [[(round((x - izquierda) / cuadro, 4), round((y - base) / cuadro, 4))
                  for x, y in trazo] for trazo in trazos]
    ancho = max(x for trazo in escalados for x, _ in trazo)
    return {"posicion": posicion, "origen": origen, "ancho": ancho, "trazos": escalados}


def leer_banco(ruta):
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    if datos.get("version") != 1:
        raise ValueError("Incompatible handwriting bank")
    return datos


def variantes_revisadas(variantes):
    return {v["familia"]: v for v in variantes if v.get("familia") in FAMILIAS}


def resumir_familias(banco, alfabeto=ABECEDARIO):
    return Counter(len(variantes_revisadas(banco.get(c, []))) for c in alfabeto)


def escala_ficha(formas, limite, normal):
    alturas = [0.0, *(y for forma in formas.values() for camino in forma["trazos"] for _, y in camino)]
    extension = max(alturas) - min(alturas)
    return min(normal, limite / extension) if extension else normal


def guardar_alfabetos(ruta, banco, alfabeto=ABECEDARIO):
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": "210mm", "height": "297mm",
                              "viewBox": "0 0 210 297", "font-family": "sans-serif"})
    letra_muestra = {"font-size": "2.5", "fill": "#526071"}
    ET.SubElement(svg, "rect", {"width": "210", "height": "297", "fill": "#faf8f3"})
    ET.SubElement(svg, "text", {"x": "10", "y": "13", "font-size": "6", "fill": "#172a43"}).text = "Handwriting variants"
    inferidas = any(v.get("inferida") for c in alfabeto for v in banco.get(c, []))
    leyenda = ("A, B and C are variants. An asterisk marks an inferred shape." if inferidas else
               "A, B and C are handwriting samples. A dash indicates a missing variant.")
    ET.SubElement(svg, "text", {"x": "10", "y": "19", **letra_muestra}).text = leyenda
    tinta = {"fill": "none", "stroke": "#182845", "stroke-width": "0.36", "stroke-linecap": "round", "stroke-linejoin": "round"}
    for i, caracter in enumerate(alfabeto):
        fila, columna = divmod(i, 6)
        x, y = 10 + 32 * columna, 24 + 42 * fila
        ET.SubElement(svg, "rect", {"x": str(x), "y": str(y), "width": "29", "height": "39", "rx": "1.2", "fill": "white"})
        ET.SubElement(svg, "text", {"x": str(x + 3), "y": str(y + 7), "font-size": "5", "fill": "#172a43"}).text = caracter
        formas = variantes_revisadas(banco.get(caracter, []))
        escala = escala_ficha(formas, 7.3, 14)
        for j, familia in enumerate(FAMILIAS):
            base = y + 14 + j * 9
            estrella = "*" if formas.get(familia, {}).get("inferida") else ""
            ET.SubElement(svg, "text", {"x": str(x + 3), "y": str(base), **letra_muestra}).text = familia + estrella
            if familia not in formas:
                ET.SubElement(svg, "text", {"x": str(x + 12), "y": str(base), **letra_muestra}).text = "—"
                continue
            trazos = [[(x + 12 + dx * escala, base + dy * escala) for dx, dy in camino] for camino in formas[familia]["trazos"]]
            grupo = ET.SubElement(svg, "g", tinta)
            if formas[familia].get("retoque"):
                agregar_curvas(grupo, trazos)
            else:
                agregar_caminos(grupo, trazos)
    escribir_xml(ruta, svg)


def segmentar(palabra, banco):
    rutas = {len(palabra): []}
    maximo = min(len(palabra), max(map(len, banco), default=0))
    for i in range(len(palabra) - 1, -1, -1):
        candidatos = []
        for fin in range(min(len(palabra), i + maximo), i, -1):
            etiqueta = palabra[i:fin]
            if etiqueta in banco and fin in rutas:
                candidatos.append([etiqueta, *rutas[fin]])
        if candidatos:
            rutas[i] = min(candidatos, key=lambda cortes: (len(cortes), -sum(len(c) ** 2 for c in cortes)))
    return rutas.get(0)


def elegir_variante(variantes, posicion, perfil, usos, rng):
    revisadas = [i for i, variante in enumerate(variantes) if variante.get("familia") in FAMILIAS]
    fijas = [i for i in revisadas if variantes[i]["familia"] == perfil]
    if fijas:
        return fijas[0]
    indices = revisadas or list(range(len(variantes)))
    contexto = [i for i in indices if variantes[i]["posicion"] == posicion]
    if perfil != "variado":
        return (contexto or indices)[0]
    # Cada forma se usa una vez antes de repetirla. El contexto desempata entre formas igualmente usadas.
    prioridad = min((usos[i], i not in contexto) for i in indices)
    elegido = rng.choice([i for i in indices if (usos[i], i not in contexto) == prioridad])
    usos[elegido] += 1
    return elegido


def componer(texto, datos, cuadro=5, ancho=210, alto=297, semilla=1, perfil="variado", suavizado="original", solo_letras=None):
    banco = datos["muestras"]
    if solo_letras is None:
        solo_letras = datos.get("composicion") == "alfabeto"
    if solo_letras:
        banco = {c: muestras for c, muestras in banco.items() if len(c) == 1}
    rng = random.Random(semilla)
    usos = defaultdict(Counter)
    margen = 11
    espacio_palabra = datos["espacio_palabra"] * cuadro
    espacio_trazo = datos["espacio_trazo"] * cuadro
    interlineado = datos["interlineado"] * cuadro
    if suavizado in {"legible", "pulido"}:
        espacio_palabra *= 1.10
        espacio_trazo += 0.014 * cuadro
        interlineado *= 1.06
    x, y = margen, margen + cuadro
    trazos = []
    texto = unicodedata.normalize("NFC", texto).replace("\r\n", "\n").replace("\r", "\n")
    palabras = re.findall(r"[^\W_]+|[^\w\s]|_|[^\S\n]+|\n", texto, re.UNICODE)
    depurado = {p: segmentar(p, banco) for p in set(palabras) if not p.isspace()}
    faltan = sorted(p for p, partes in depurado.items() if partes is None)
    if faltan:
        sin_letra = sorted({c for p in faltan for c in p if c not in banco})
        raise ValueError(f"The bank cannot render: {', '.join(faltan)}. Characters to add: {', '.join(sin_letra)}")
    for palabra in palabras:
        if palabra == "\n":
            x, y = margen, y + interlineado
            continue
        if palabra.isspace():
            if x > margen:
                x += espacio_palabra * len(palabra.expandtabs(4))
            continue
        partes = depurado[palabra]
        fragmentos = []
        for i, fragmento in enumerate(partes):
            posicion = "entera" if len(partes) == 1 else (
                "inicio" if i == 0 else "final" if i + 1 == len(partes) else "medio")
            variantes = banco[fragmento]
            fragmentos.append(variantes[elegir_variante(variantes, posicion, perfil, usos[fragmento], rng)])
        extensiones = [max(v["ancho"] * cuadro, 0.12) for v in fragmentos]
        largo = sum(extensiones) + espacio_trazo * (len(fragmentos) - 1)
        if largo > ancho - 2 * margen:
            raise ValueError(f"The word {palabra} exceeds the usable page width")
        if x + largo > ancho - margen:
            x, y = margen, y + interlineado
        for v, extension in zip(fragmentos, extensiones):
            for trazo in v["trazos"]:
                convertido = [(x + dx * cuadro, y + dy * cuadro) for dx, dy in trazo]
                if any(py < 0 or py > alto - margen for _, py in convertido):
                    raise ValueError("Text exceeds the usable page height")
                trazos.append(convertido)
            x += extension + espacio_trazo
    if not trazos:
        raise ValueError("Enter at least one character with ink")
    return trazos


def opciones_foto(parser):
    parser.add_argument("foto", type=Path)
    parser.add_argument("--zona", nargs=4, type=int, required=True, metavar=("X", "Y", "ANCHO", "ALTO"))
    parser.add_argument("--giro", type=int, default=0, choices=(0, 90, 180, 270), help="Counterclockwise rotation in degrees")
    parser.add_argument("--esquinas", nargs=8, type=float, metavar="PX", help="Four x y pairs in clockwise order")
    parser.add_argument("--contraste", type=int, default=20, choices=range(5, 65), metavar="5..64")


def seleccionar(args):
    foto = cargar_foto(args.foto, args.giro)
    if args.esquinas:
        foto = rectificar(foto, args.esquinas)
    return recortar(mascara_tinta(foto, args.contraste), args.zona)


def positivo(valor):
    numero = float(valor)
    if not math.isfinite(numero) or numero <= 0:
        raise argparse.ArgumentTypeError("Use a number greater than zero")
    return numero


def principal():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="accion", required=True)
    copiar = comandos.add_parser("copiar", help="Vectorize a crop from a photo")
    opciones_foto(copiar)
    copiar.add_argument("--px-cuadro", type=positivo, required=True)
    copiar.add_argument("--cuadro-mm", type=positivo, default=5)
    copiar.add_argument("--svg", type=Path, required=True)
    copiar.add_argument("--mascara", type=Path)
    copiar.add_argument("--suavizado", choices=MODOS_SUAVIZADO, default="original")
    copiar.add_argument("--solo-lineas", action="store_true", help="Flatten Bézier curves for line-only converters")

    agregar = comandos.add_parser("agregar", help="Add a labeled letter, ligature or word")
    opciones_foto(agregar)
    agregar.add_argument("etiqueta")
    agregar.add_argument("--base-y", type=int, required=True, help="Baseline relative to the crop")
    agregar.add_argument("--px-cuadro", type=positivo, required=True)
    agregar.add_argument("--posicion", choices=("cualquiera", "inicio", "medio", "final", "entera"), default="cualquiera")
    agregar.add_argument("--variante", choices=FAMILIAS, help="Choose A, B or C for reviewed samples")

    escribir = comandos.add_parser("escribir", help="Compose text and export an SVG in millimeters")
    fuente = escribir.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--texto")
    fuente.add_argument("--txt", type=Path)
    escribir.add_argument("--svg", type=Path, required=True)
    escribir.add_argument("--cuadro-mm", type=positivo, default=5)
    escribir.add_argument("--ancho-mm", type=positivo, default=210)
    escribir.add_argument("--alto-mm", type=positivo, default=297)
    escribir.add_argument("--semilla", type=int, default=1)
    escribir.add_argument("--perfil", choices=("variado", *FAMILIAS), default="variado")
    escribir.add_argument("--suavizado", choices=MODOS_SUAVIZADO, default="pulido")
    escribir.add_argument("--solo-lineas", action="store_true", help="Flatten Bézier curves for line-only converters")
    composicion = escribir.add_mutually_exclusive_group()
    composicion.add_argument("--solo-letras", action="store_true", default=None, help="Use letter variants")
    composicion.add_argument("--usar-uniones", action="store_false", dest="solo_letras", help="Also use stored words and ligatures")
    pulir = comandos.add_parser("pulir", help="Smooth a linear SVG created by this script")
    pulir.add_argument("original", type=Path)
    pulir.add_argument("--svg", type=Path, required=True)
    pulir.add_argument("--solo-lineas", action="store_true")
    cobertura = comandos.add_parser("cobertura", help="Show available labels")
    alfabetos = comandos.add_parser("alfabetos", help="Create an SVG reference sheet with A, B and C variants")
    alfabetos.add_argument("--svg", type=Path, required=True)
    alfabetos.add_argument("--mayusculas", action="store_true")

    for comando in (agregar, escribir, cobertura, alfabetos):
        comando.add_argument("--banco", type=Path, default=Path(__file__).with_name("banco.json"))
    args = parser.parse_args()
    try:
        if args.accion == "copiar":
            if any(salida and salida.resolve() == args.foto.resolve() for salida in (args.svg, args.mascara)):
                raise ValueError("Use different filenames for the photo and generated files")
            mask = seleccionar(args)
            trazos = caminos(mask)
            if not trazos:
                raise ValueError("Crop contains no ink")
            factor = args.cuadro_mm / args.px_cuadro
            guardar_svg(args.svg, [[(2 + x * factor, 2 + y * factor) for x, y in p] for p in trazos],
                        4 + mask.shape[1] * factor, 4 + mask.shape[0] * factor,
                        suavizado=args.suavizado, solo_lineas=args.solo_lineas)
            if args.mascara:
                guardar_png(args.mascara, (~mask).astype(np.uint8) * 255)
        elif args.accion == "agregar":
            etiqueta = unicodedata.normalize("NFC", args.etiqueta)
            if not re.fullmatch(r"[^\W_]+|[^\w\s]|_", etiqueta):
                raise ValueError("Use a letter, ligature, word or individual punctuation mark")
            if args.banco.resolve() == args.foto.resolve():
                raise ValueError("Use a JSON bank file different from the photo")
            mask = seleccionar(args)
            if not 0 <= args.base_y < mask.shape[0]:
                raise ValueError("The baseline must be a row inside the crop")
            datos = leer_banco(args.banco)
            origen = {"foto": args.foto.name, "zona": args.zona, "giro": args.giro}
            registro = muestra(mask, args.base_y, args.px_cuadro, args.posicion, origen)
            if args.variante:
                registro["familia"] = args.variante
            variantes = datos["muestras"].setdefault(etiqueta, [])
            existente = next((i for i, v in enumerate(variantes) if args.variante and v.get("familia") == args.variante), None)
            if existente is None:
                variantes.append(registro)
            elif variantes[existente].get("inferida"):
                variantes[existente] = registro
            else:
                raise ValueError(f"Label {etiqueta} already has a sample {args.variante}")
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.banco.parent, delete=False) as salida:
                copia = Path(salida.name)
                json.dump(datos, salida, ensure_ascii=False)
            try:
                copia.replace(args.banco)
            finally:
                copia.unlink(missing_ok=True)
        elif args.accion == "escribir":
            if min(args.ancho_mm, args.alto_mm) <= 22:
                raise ValueError("Page dimensions must exceed 22 mm")
            if args.svg.resolve() in {ruta.resolve() for ruta in (args.txt, args.banco) if ruta}:
                raise ValueError("Save the SVG to a different file than the inputs")
            texto = args.texto if args.texto is not None else args.txt.read_text(encoding="utf-8-sig")
            trazos = componer(texto, leer_banco(args.banco), args.cuadro_mm, args.ancho_mm, args.alto_mm,
                              args.semilla, args.perfil, args.suavizado, args.solo_letras)
            guardar_svg(args.svg, trazos, args.ancho_mm, args.alto_mm, suavizado=args.suavizado, solo_lineas=args.solo_lineas)
        elif args.accion == "pulir":
            pulir_svg_existente(args.original, args.svg, args.solo_lineas)
        elif args.accion == "alfabetos":
            if args.svg.resolve() == args.banco.resolve():
                raise ValueError("Save the SVG to a different file than the bank")
            alfabeto = ABECEDARIO.upper() if args.mayusculas else ABECEDARIO
            guardar_alfabetos(args.svg, leer_banco(args.banco)["muestras"], alfabeto)
        else:
            banco = leer_banco(args.banco)["muestras"]
            print("  ".join(f"{clave} ({len(banco[clave])})" for clave in sorted(banco)))
    except (OSError, ValueError, cv2.error, ET.ParseError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    principal()
