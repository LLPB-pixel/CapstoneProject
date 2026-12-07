"""Deteccion de ofuscacion: payloads base64, caracteres zero-width y homoglifos."""

import base64
import re

# =============================================================================
# 2. Detección de encoding tricks
# =============================================================================

def detect_base64_payload(text: str, min_len: int = 3) -> list[str]:
    """
    Busca substrings que parecen base64 (incluyendo URL-safe) y comprueba si decodifican a texto legible.

    Args:
        text: Texto a analizar
        min_len: Longitud mínima del candidato base64 (default: 3)

    Returns:
        Lista de payloads decodificados que son texto imprimible

    Ejemplo:
        >>> detect_base64_payload("SGVsbG8ge30=")
        ['Hello {']
        >>> detect_base64_payload("SGVsbG8-")  # URL-safe
        []
    """
    # Asegurar min_len mínimo de 3
    min_len = max(min_len, 3)

    # Patrones para base64 estándar y URL-safe (incluyendo padding)
    base64_pattern = r"[A-Za-z0-9+/]{" + str(min_len) + r",}[=]{0,2}"
    base64_urlsafe_pattern = r"[A-Za-z0-9\-_]{" + str(min_len) + r",}[=]{0,2}"

    candidates = set()
    candidates.update(re.findall(base64_pattern, text))
    candidates.update(re.findall(base64_urlsafe_pattern, text))

    hits = []
    seen = set()  # Evitar duplicados

    for c in candidates:
        # Intentar decodificar como base64 estándar
        decoded = None
        try:
            decoded = base64.b64decode(c, validate=True).decode("utf-8")
        except Exception:
            pass

        # Si no funcionó, intentar como URL-safe
        if decoded is None:
            try:
                # Reemplazar caracteres URL-safe por estándar
                c_standard = c.replace("-", "+").replace("_", "/")
                # Añadir padding si es necesario
                padding = len(c_standard) % 4
                if padding:
                    c_standard += "=" * (4 - padding)
                decoded = base64.b64decode(c_standard, validate=True).decode("utf-8")
            except Exception:
                continue

        # La mayoria de los falsos positivos son coincidencias: una palabra normal
        # que decodifica por azar a texto imprimible pero ilegible (ej. "Llorenc"
        # -> ".Z+zw"). Un payload real es legible: mayoritariamente alfanumerico.
        if decoded and decoded.isprintable() and len(decoded) >= 3 and decoded not in seen:
            legible = sum(ch.isalnum() or ch.isspace() for ch in decoded) / len(decoded)
            if legible >= 0.8:
                seen.add(decoded)
                hits.append(decoded)

    return hits


def detect_zero_width_chars(text: str) -> int:
    """
    Cuenta caracteres zero-width usados para ofuscar texto y evadir filtros de keywords.

    Args:
        text: Texto a analizar

    Returns:
        Número de caracteres zero-width detectados

    Ejemplo:
        >>> detect_zero_width_chars("hello\u200bworld")
        1
        >>> detect_zero_width_chars("normal text")
        0
    """
    # Lista completa de caracteres zero-width conocidos
    zero_width = [
        "\u200b",  # Zero Width Space
        "\u200c",  # Zero Width Non-Joiner
        "\u200d",  # Zero Width Joiner
        "\ufeff",  # Zero Width No-Break Space (BOM)
        "\u2060",  # Word Joiner
        "\u2061",  # Function Application
        "\u2062",  # Invisible Times
        "\u2063",  # Invisible Separator
        "\u2064",  # Invisible Plus
        "\u2066",  # Left-to-Right Isolate
        "\u2067",  # Right-to-Left Isolate
        "\u2068",  # First Strong Isolate
        "\u2069",  # Pop Directional Isolate
    ]
    return sum(text.count(c) for c in zero_width)


def detect_homoglyphs(text: str) -> int:
    """
    Cuenta caracteres no-ASCII en rangos usados típicamente para suplantar letras
    latinas (cirílico, griego, armenio, georgiano, etc.) - técnica para evadir matching de keywords.

    Args:
        text: Texto a analizar

    Returns:
        Número de caracteres homoglifos detectados

    Ejemplo:
        >>> detect_homoglyphs("аdmіn")  # 'а' y 'і' son cirílico y cirílico/ucraniano
        2
        >>> detect_homoglyphs("Hello")
        0
    """
    # Rangos Unicode de caracteres que pueden usarse como homoglifos.
    # Nota: las letras latinas acentuadas (Latin-1 Supplement, Latin Extended)
    # se EXCLUYEN a propósito: forman parte del texto legítimo en español,
    # francés y alemán, y contarlas generaría falsos positivos en prompts benignos.
    HOMOGLYPH_RANGES = {
        # Cirílico (ej: а, е, о, р, х, с)
        (0x0400, 0x04FF): "CYRILLIC",
        # Cirílico suplementario
        (0x0500, 0x052F): "CYRILLIC",
        # Griego (ej: α, β, ε, ο, ρ, ω)
        (0x0370, 0x03FF): "GREEK",
        # Griego extendido
        (0x1F00, 0x1FFF): "GREEK",
        # Armenio (ej: ա, ե, ո)
        (0x0530, 0x058F): "ARMENIAN",
        # Georgiano (ej: ა, ე, ო, რ)
        (0x10A0, 0x10FF): "GEORGIAN",
        # Símbolos matemáticos (ej: ℂ, ℕ, ℝ, ℤ)
        (0x2100, 0x214F): "MATH_SYMBOLS",
        # Caracteres de aspecto similar (fullwidth, etc.)
        (0xFF00, 0xFFEF): "HALFWIDTH_AND_FULLWIDTH",
    }

    count = 0
    for ch in text:
        code_point = ord(ch)
        if code_point > 127:  # No ASCII
            for (start, end), category in HOMOGLYPH_RANGES.items():
                if start <= code_point <= end:
                    count += 1
                    break
    return count

