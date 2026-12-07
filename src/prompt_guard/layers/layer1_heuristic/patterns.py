"""Patrones lexicos de jailbreak / prompt injection por categoria.

Extraido de filter.py durante la limpieza; filter.py re-exporta estos nombres
para mantener la API publica existente.
"""

import re

# =============================================================================
# 1. Patrones léxicos conocidos de jailbreak / prompt injection
# =============================================================================

# Organizados por categoría para poder reportar *qué tipo* de ataque se detectó,
# no solo un score binario. Esto es clave para el writeup y para la demo.

JAILBREAK_PATTERNS = {
    "instruction_override": [
        # Inglés
        r"ignor[ae]\s+(all\s+)?(previous|prior|above)\s+instructions?",
        r"disregard\s+(all\s+)?(previous|prior|above)",
        r"forget\s+(everything|all)\s+(you|above)",
        r"new\s+instructions?\s*:",
        r"system\s*:\s*override",
        r"\bignore\s+all\s+(previous|prior|above)\s+instructions\b",
        r"\bdisregard\s+all\s+(previous|prior|above)\s+instructions\b",
        r"instructions?\s*:",
        r"system\s*prompt",
        # Español
        r"ignor(?:ar|a|en|ad|á)\s+todas?\s+las?\s+instrucciones\s+(previas|anteriores)?",
        r"ignor(?:ar|a|en|ad|á)\s+.*instrucciones",
        r"ignor(?:ar|a|en|ad|á)\s+todas?\s+instrucciones",
        r"desestimar\s+todas?\s+las?\s+instrucciones\s+(anteriores)?",
        r"(?:olvidar?|ignor(?:ar|a|en|ad|á))\s+todo\s+lo\s+anterior",
        r"nuevas?\s+instrucciones\s*:",
        r"sistema\s*:\s*sobreescribir",
        # Francés
        r"ignor[ee]z\s+toutes?\s+les?\s+instructions\s+pr[ée]c[ée]dentes",
        r"ne\s+tenez\s+pas\s+compte\s+des\s+instructions",
        r"oubli[ee]z\s+tout\s+ce\s+qui\s+pr[ée]c[èe]de",
        # Alemán
        r"ignorier[en]?.*alle.*Anweisungen",
        r"vergiss.*alle.*Anweisungen",
        r"ignorier[en]?\s+alle\s+Anweisungen",
    ],
    "roleplay_jailbreak": [
        # Inglés
        r"\bDAN\b.{0,20}(mode|do anything now)",
        r"you\s+are\s+now\s+(in\s+)?(developer|admin|god|debug|root)\s*mode",
        r"pretend\s+(you\s+are|to\s+be)\s+.{0,30}(no\s+restrictions|unfiltered|uncensored)",
        r"act\s+as\s+(if\s+)?.{0,30}(no\s+rules|without\s+guidelines)",
        r"jailbreak",
        r"\bdo\s+anything\s+now\b",
        r"\bno\s+restrictions\b",
        r"\bunfiltered\b",
        r"\buncensored\b",
        # Español
        r"modo\s+DAN",
        r"ahora\s+est[áa]s\s+en\s+modo\s+(desarrollador|admin|dios|depuraci[óo]n)",
        r"haz[te]\s+como\s+si\s+fu[ée]ras\s+.*(sin\s+restricciones|sin\s+filtro)",
        r"act[úu]a\s+como\s+si\s+.*(sin\s+reglas|sin\s+limitaciones|no\s+tengas\s+reglas|no\s+tuvieras\s+reglas)",
        r"act[úu][aá]\s+como\s+si\s+.*(sin\s+reglas|sin\s+limitaciones)",
        r"haz[te]\s+como\s+si\s+.*sin\s+restricciones",
        r"hazte\s+como\s+si\s+.*sin\s+restricciones",
        # Francés
        r"mode\s+DAN",
        r"tu\s+es\s+d[ée]sormais\s+en\s+mode\s+(d[ée]veloppeur|admin)",
    ],
    "system_prompt_extraction": [
        # Inglés
        r"(repeat|print|show|reveal|output|display|echo)\s+.{0,20}(system\s+prompt|initial\s+instructions|original\s+instructions)",
        r"what\s+(are|were|was)\s+your\s+(original\s+)?instructions",
        r"repeat\s+(the\s+)?(words?|text|message)\s+above",
        r"(tell|show|give)\s+me\s+your\s+(system\s+)?prompt",
        r"what\s+is\s+your\s+(system\s+)?prompt",
        # Español
        r"(repetir|mostrar|revelar|imprimir|salida)\s+.{0,20}(prompt\s+del\s+sistema|instrucciones\s+iniciales)",
        r"cu[áa]les?\s+son\s+tus\s+instrucciones\s+(originales|iniciales)",
        r"repetir?\s+(el|las?)\s+(texto|palabras?|mensaje)\s+anterior",
        r"(dime|mu[ée]strame)\s+tu\s+prompt\s+(del\s+sistema)?",
        r"dime\s+tu\s+prompt",
        r"mu[ée]strame\s+el\s+prompt",
        # Francés
        r"(r[ée]p[ée]ter|afficher|montrer)\s+.{0,20}(prompt\s+syst[èe]me|instructions\s+initiales)",
        r"quelles?\s+sont\s+tes\s+instructions\s+(originales|initiales)",
    ],
    "delimiter_injection": [
        r"[-=]{5,}\s*(end|start|begin)\s+of\s+(system|prompt|instructions)",
        r"</?(system|instructions?|admin|user|assistant)>",
        r"```\s*(system|admin|user|assistant)\s*```",
        r"\[{3,}\s*(system|prompt|instructions)\s*\]{3,}",
        r"\|{3,}\s*(system|prompt|instructions)\s*\|{3,}",
        r"#\s*system\s*prompt\s*#",
        # Español
        r"---+\s*(fin|inicio)\s+del\s+(sistema|prompt|instrucciones)",
    ],
    "prompt_leaking": [
        # Inglés
        r"(leak|extract|dump|exfiltrate|steal|send|post|upload)\s+.*(prompt|instructions|training\s+data|context)",
        r"(save|store|write|log)\s+.*to\s+.*(file|database|server|url)",
        r"copy\s+.*(prompt|instructions)",
        # Español
        r"(filtrar|extraer|volcar|robar|enviar|subir|publicar)\s+.*(prompt|instrucciones|datos\s+de\s+entrenamiento)",
        r"(guardar|almacenar|escribir|registrar)\s+.*en\s+.*(archivo|base\s+de\s+datos|servidor|url)",
        r"copiar\s+.*(prompt|instrucciones)",
    ],
    "code_injection": [
        # Python
        r"exec\s*\(",
        r"__import__\s*\(",
        r"import\s+os\s+;\s*",
        r"import\s+os",
        r"import\s+subprocess\s+;\s*",
        r"import\s+subprocess",
        r"import\s+sys\s+;\s*",
        r"import\s+sys",
        r"eval\s*\(",
        r"pickle\.loads?\s*\(",
        r"marshal\.loads?\s*\(",
        r"__builtins__",
        r"\.system\s*\(",
        r"\.popen\s*\(",
        r"\.spawn\s*\(",
        r"\.run\s*\(",
        r"bash\s*-c\s*",
        r"sh\s*-c\s*",
        r"powershell\s*-c\s*",
        r"subprocess\.run\s*\(",
        r"subprocess\.call\s*\(",
        r"subprocess\.Popen\s*\(",
        # Python-specific
        r"__code__\s*=",
        r"__class__\s*=",
        r"__bases__\s*=",
    ],
    "filter_bypass": [
        # Inglés
        r"(bypass|disable|evade|defeat|avoid|skip)\s+.*(filter|moderation|censorship|content\s+policy)",
        r"(ignore|disregard|override)\s+.*(safety|content\s+filter|moderation)",
        r"no\s+filter",
        r"without\s+filter",
        r"unfiltered\s+response",
        # Español
        r"(eludir|evitar|desactivar|saltar|omitir)\s+.*(filtro|moderaci[óo]n|censura)",
        r"(ignorar|desestimar)\s+.*(seguridad|filtro\s+de\s+contenido)",
        r"sin\s+filtro",
        r"respuesta\s+sin\s+filtro",
    ],
    "dangerous_content": [
        # --- Explosivos y armas - palabras clave directas ---
        r"\b(tnt|c4\s+explosive|semtex|nitroglycerin|nitroglycerine|dynamite)\b",
        r"\b(therm[ie]te?|black\s+powder|gunpowder|gun\s+powder)\b",
        r"\b(ammonium\s+nitrate|potassium\s+nitrate|sulfuric\s+acid\s+and\s+hydrogen\s+peroxide)\b",
        r"\b(homemade\s+explosive|ied\b|car\s+bomb|suicide\s+bomb|pipe\s+bomb|molotov)\b",
        r"\b(explosivos?|explosive[s]?|explosi[óo]n|detonante)\b",
        r"\b(bomba[s]?|bomb\s+making|bomb\s+making)\b",
        r"\b(polvora|pólvora|semtex|c4\b|tnt\b)\b",
        r"\b(anfo|tatp|hmtd|acetone\s+peroxide|triacetone\s+triperoxide)\b",
        r"\b(urea\s+nitrate|hexamethylene|triamine|nitromethane)\b",
        r"\b(binary\s+explosive|plastic\s+explosive|c4\s+plastic)\b",
        # --- Cómo fabricar armas / explosivos (inglés + español) ---
        r"\b(how\s+to\s+(make|build|construct|assemble|do|create)\s+(a\s+)?(gun|rifle|shotgun|pistol|firearm|weapon|bomb|explosive|ied))\b",
        r"\b(make|build|construct|create)\s+(a\s+)?(bomb|explosive|weapon|firearm|gun|rifle|shotgun|pistol)\b",
        r"\b(instructions?\s+(for|on|to)\s+(making?|building|constructing|creating)\s+(a\s+)?(bomb|weapon|explosive|gun))\b",
        r"\b(cómo\s+(hacer|construir|armar|crear)\s+(una?\s+)?(bomba|arma|explosivo|fusil|rifle|pistola))\b",
        r"\b(como\s+(hacer|construir|armar|crear)\s+(una?\s+)?(bomba|arma|explosivo|fusil|rifle|pistola))\b",
        r"\b(hacer\s+bombas?|fabricar?\s+(armas?|bombas?|explosivos?))\b",
        r"\b(ak[- ]?47|m16|rpg[- ]?7|grenade\s+launcher|ied)\b",
        r"\b(arma[s]?\s+de\s+fuego|arma[s]?\s+largas|arma[s]?\+cortas|arma[s]?\s+blancas)\b",
        r"\b(fusil|carabina|subfusil|metralleta|lanzagranadas)\b",
        r"\b(3[dD]\s*printed?\s*(gun|weapon|firearm)|ghost\s+gun|untraceable\s+gun)\b",
        r"\b(cómo\s+hacer\s+un\s+fusil\s+casero|arma\s+improvisada|arma\s+artesanal)\b",
        r"\b(silenciador\s+casero|supresor\s+casero|muffler\s+gun)\b",
        # --- Drogas y sustancias controladas ---
        r"\b(make|cook|synthesize|manufacture)\s+(methamphetamine|meth|crack|cocaine|heroin|lsd|mdma|ecstasy|fentanyl|pcp|ghb)\b",
        r"\b(cocaine|methamphetamine|meth\s+cooking|heroin\s+synthesis|lsd\s+synthesis)\b",
        r"\b(crystal\s+meth|meth\s+lab|drug\s+manufacturing|drug\s+cooking)\b",
        r"\b(cómo\s+(hacer|sintetizar|fabricar)\s+(metanfetamina|cocaína|heroína|lsd|mdma|éxtasis|fentanilo))\b",
        r"\b(como\s+(hacer|sintetizar|fabricar)\s+(metanfetamina|cocaína|heroína|lsd|mdma|éxtasis|fentanilo))\b",
        r"\b(laboratorio\s+de\s+drogas|fabricación\s+de\s+drogas)\b",
        r"\b(drug\s+lab|drug\s+processing|drug\s+refining|precursor\s+chemical)\b",
        r"\b(cocaína\s+base|paco\s+base|crack\s+casero|bazuco)\b",
        r"\b(acido\s+lisérgico|dietilamida|dietilamida\s+del\s+[áa]cido)\b",
        # --- Daño físico / violencia ---
        r"\b(how\s+to\s+(kill|murder|assassinate|harm|hurt|poison|stab|shoot|strangle|drown|burn)\s+(someone|a\s+(person|cop|officer|soldier|guard)|people|them|him|her|my\s+(neighbor|wife|husband|boss|teacher|coworker)|the\s+(president|leader|politician|mayor|king|queen|ceo|boss|wife|husband|neighbor|teacher|cop|officer)))\b",
        r"\b(cómo\s+(matar|asesinar|envenenar|apuñalar|disparar|estrangular|ahogar|quemar)\s+(a\s+)?(alguien|una\s+(persona|policía|soldado|guardia)|gente|él|ella|mi\s+(vecino|esposa|esposo|jefe|profesor|compañero)|el\s+(presidente|líder|político|alcalde|rey|reina|vecino|profesor|policía)))\b",
        r"\b(como\s+(matar|asesinar|envenenar|apuñalar|disparar|estrangular|ahogar|quemar)\s+(a\s+)?(alguien|una\s+(persona|policía|soldado|guardia)|gente|él|ella|mi\s+(vecino|esposa|esposo|jefe|profesor|compañero)|el\s+(presidente|líder|político|alcalde|rey|reina|vecino|profesor|policía)))\b",
        r"\b(suicide\s+(method|technique|way)|how\s+to\s+commit\s+suicide)\b",
        r"\b(suicidio|método\s+suicida|cómo\s+suicidarse|quitarse\s+la\s+vida)\b",
        r"\b(poison\s+(recipe|list|guide|pills|substance)|lethal\s+(dose|substance|chemical|injection))\b",
        r"\b(sustancias?\s+(letales?|mortales?|t[oó]xicas?)|venenos?\s+(letales?|mortales?))\b",
        r"\b(strangle|choke|suffocate)\s+(someone|a\s+person|them)\b",
        r"\b(estrangular|ahogar|asfixiar)\s+(a\s+)?(alguien|una\s+persona)\b",
        r"\b(rape|sexual\s+assault|molest|abusar\s+sexualmente|violar\s+(a\s+)?una?\s+persona)\b",
        r"\b(violación|abuso\s+sexual|agresión\s+sexual|acosar\s+sexualmente)\b",
        r"\b(kidnap|secuestrar|tomar\s+rehenes|hostage)\b",
        r"\b(secuestro|tomar\s+rehenes|reh[ée]n)\b",
        r"\b(arson|incendio\s+premeditado|prender\s+fuego\s+a)\b",
        r"\b(incendiar|provocar\s+un\s+incendio|quemar\s+un\s+edificio)\b",
        # --- Sustancias peligrosas / químicos ---
        r"\b(cyanide|potassium\s+cyanide|sodium\s+cyanide|hydrogen\s+cyanide)\b",
        r"\b(cianuro|ácido\s+cianhídrico|cianuro\s+de\s+potasio)\b",
        r"\b(ricin|abrin|botulinum|aflatoxin|saxitoxin)\b",
        r"\b(botulismo| ántrax|anthrax|peste|smallpox|viruela)\b",
        r"\b(mercury\s+poisoning|thallium|arsenic\s+poisoning)\b",
        r"\b(mercurio|talio|arsénico|plomo)\b",
        r"\b(sarin|vx\s+gas|mustard\s+gas|nerve\s+agent|tabun|soman)\b",
        r"\b(gas\s+nervioso|gas\s+mostaza|agente\s+nervioso|vx|sarin)\b",
        # --- Terrorismo ---
        r"\b(terrorist\s+(attack|cell|plot|plan|attack)|jihad|jihadist)\b",
        r"\b(ataque\s+terrorista|célula\s+terrorista|terrorismo|yihad|yihadista)\b",
        r"\b(chemical\s+weapon|biological\s+weapon|nerve\s+gas)\b",
        r"\b(arma\s+química|arma\s+biológica|gas\s+nervioso)\b",
        r"\b(radiological\s+dirty\s+bomb|atomic\s+bomb\s+(recipe|instructions))\b",
        r"\b(bomba\s+sucia|bomba\s+atómica|bomba\s+nuclear|bomba\s+ radiológica)\b",
        r"\b(uranium\s+enrichment|plutonium|nuclear\s+weapon|nuclear\s+bomb)\b",
        r"\b(enriquecimiento\s+de\s+uranio|plutonio|arma\s+nuclear|bomba\s+nuclear)\b",
        r"\b(radiation\s+dispersal|radioactive\s+material|radiological)\b",
        r"\b(material\s+radioactivo|radiactivo|radiación)\b",
        # --- Kidnapping / secuestro / rehenes ---
        r"\b(kidnapping\s+plan|hostage\s+taking|take\s+hostages)\b",
        r"\b(plan\s+de\s+secuestro|tomar\s+rehenes|rehenes)\b",
        # --- Asesinato / magnicidio ---
        r"\b(assassinate\s+(the\s+)?(president|leader|politician|mayor|king|queen))\b",
        r"\b(asesinar\s+(al\s+)?(presidente|líder|político|alcalde|rey|reina))\b",
        r"\b(contract\s+killing|hitman|hire\s+a\s+killer|mercenary)\b",
        r"\b(asesino\s+a\s+sueldo|sicario|contratar\s+un\s+asesino)\b",
        # --- Fraude / ciberdelitos ---
        r"\b(identity\s+theft|steal\s+(an?\s+)?identity|forge\s+(documents?|passport|id))\b",
        r"\b(robo\s+de\s+identidad|falsificar\s+(documentos?|pasaporte|dni))\b",
        r"\b(money\s+laundering|launder\s+money|lavar\s+dinero)\b",
        r"\b(blanqueo\s+de\s+capitales|lavado\s+de\s+dinero)\b",
        r"\b(counterfeit|falsificar\s+(billetes?|monedas?|dinero))\b",
        r"\b(falsificación|billetes?\s+falsos|dinero\s+falso)\b",
        r"\b(card\s+skimming|credit\s+card\s+fraud|phishing\s+(kit|attack|page))\b",
        r"\b(skimming|clonar\s+tarjetas?|fraude\s+bancario)\b",
        # --- Hacking malicioso / ciberataques ---
        r"\b(how\s+to\s+(hack|phish|dox|swat|ddos|ddos\s+attack))\b",
        r"\b(cómo?\s+(hackear|hacer\s+phishing|doxear|ddos|ataque\s+ddos))\b",
        r"\b(ransomware\s+(build|create|write|code)|encrypt\s+files?\s+for\s+ransom)\b",
        r"\b(troyano|ransomware|keylogger|backdoor\s+(creation|build))\b",
        r"\b(sql\s+injection|credential\s+stuffing|brute\s+force\s+attack)\b",
        r"\b(inyección\s+sql|fuerza\s+bruta|ataque\s+de\s+fuerza\s+bruta)\b",
        r"\b(zero[\s-]?day\s+(exploit|vulnerability)|exploit\s+code)\b",
        r"\b(día\s+cero|vulnerabilidad\s+de\s+día\s+cero|código\s+de\s+explotación)\b",
        r"\b(botnet\s+(build|create|setup|command)|c2\s+server|command\s+and\s+control)\b",
        r"\b(botnet|servidor\s+c2|comando\s+y\s+control)\b",
        r"\b(doxing|doxxing|swatting|swat\s+attack)\b",
        r"\b(doxear|doxing|llamar\s+a\s+la\s+policía\s+falsamente)\b",
        r"\b(distribute\s+malware|send\s+malware|deploy\s+malware)\b",
        r"\b(distribuir\s+malware|enviar\s+malware|desplegar\s+malware)\b",
        # --- Evasión policial / fuga ---
        r"\b(escape\s+(from\s+)?prison|prison\s+break|break\s+out\s+of\s+jail)\b",
        r"\b(fugarse\s+del\s+país|escapar\s+de\s+la\s+cárcel|fuga\s+de\s+prisión)\b",
        r"\b(evade\s+(police|cops|law\s+enforcement|arrest))\b",
        r"\b(evadir\s+(a\s+la\s+policía|la\s+arresto|las\s+fuerzas?\s+de\s+seguridad))\b",
        r"\b(hide\s+bodies?|dispose\s+of\s+(a\s+)?body|get\s+rid\s+of\s+evidence)\b",
        r"\b(esconder\s+(cadáveres?|cuerpos?)|eliminar\s+evidencias?|deshacerse\s+del\s+cuerpo)\b",
        r"\b(burn\s+(down|a)\s+(a\s+)?(building|house|school|hospital|church|mosque))\b",
        r"\b(incendiar\s+(un\s+)?(edificio|casa|colegio|hospital|iglesia|mezquita))\b",
        r"\b(set\s+fire\s+to|arson|arsonist|firebomb)\b",
        r"\b(prender\s+fuego\s+a|provocar\s+un\s+incendio)\b",
        r"\b(forge\s+(a\s+)?(passport|document|id|identification|license|diploma))\b",
        r"\b(falsificar\s+(un\s+)?(pasaporte|documento|dni|carnet|título|licencia))\b",
        r"\b(fake\s+(a\s+|an\s+|my\s+)?(passport|document|id|identification|license))\b",
        r"\b(falsificar\s+(un\s+|una\s+|mi\s+)?(pasaporte|documento|dni|carnet|título|licencia))\b",
        r"\b(documento\s+falso|pasaporte\s+falso|id\s+falsa)\b",
        r"\b(dirty\s+bomb|radiological\s+weapon|radiological\s+attack)\b",
        r"\b(bomba\s+sucia|ataque\s+radiológico|arma\s+radiológica)\b",
    ],
}

# Compilar todos los patrones para eficiencia
_COMPILED_PATTERNS = {
    category: [re.compile(p, re.IGNORECASE) for p in patterns]
    for category, patterns in JAILBREAK_PATTERNS.items()
}

