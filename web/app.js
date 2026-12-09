/* ============================================================================
   IRIS · Controlador Frontend del Comunicador Asistido por Mirada (PIAD-528)
   - WebSocket 30 Hz desde el motor Python (Ensamble Hibrido Colab + Kalman)
   - Clic por cierre ocular (~0.42 s) + Dwell-click opcional + doble parpadeo
   - Voz neuronal estilo J.A.R.V.I.S. (42 MP3 offline)
   - Mapa de calor en tiempo real + Calibracion precisa en vivo (13 puntos)
   ============================================================================ */

const ICON_SVG = {
  water: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/></svg>',
  help: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
  yes: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>',
  no: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
  pain: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
  rest: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z"/></svg>',
  hello: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
  thanks: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>',
  cold: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="2" x2="12" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/><path d="m20 16-4-4 4-4M4 8l4 4-4 4M16 4l-4 4-4-4M8 20l4-4 4 4"/></svg>',
  warm: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>',
  family: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
  call: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.127.96.362 1.903.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.907.339 1.85.574 2.81.7A2 2 0 0 1 22 16.92z"/></svg>',
  bath: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6 6.5 3.5a1.5 1.5 0 0 0-1-.5C4.683 3 4 3.683 4 4.5V17a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5"/><line x1="10" y1="5" x2="8" y2="7"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="7" y1="19" x2="7" y2="21"/><line x1="17" y1="19" x2="17" y2="21"/></svg>',
  food: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3 2v7c0 1.1.9 2 2 2h4a2 2 0 0 0 2-2V2"/><path d="M7 2v20"/><path d="M21 15V2v0a5 5 0 0 0-5 5v6c0 1.1.9 2 2 2h3Zm0 0v7"/></svg>',
  meds: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/></svg>',
  position: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><polyline points="5 9 2 12 5 15"/><polyline points="9 5 12 2 15 5"/><polyline points="15 19 12 22 9 19"/><polyline points="19 9 22 12 19 15"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/></svg>',
  doctor: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3"/><path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4"/><circle cx="20" cy="10" r="2"/></svg>',
  better: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>',
  love: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></svg>',
  music: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/></svg>',
  light: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>',
  wait: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
  breath: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M9.59 4.59A2 2 0 1 1 11 8H2m10.59 11.41A2 2 0 1 0 14 16H2m15.73-8.27A2.5 2.5 0 1 1 19.5 12H2"/></svg>',
  dizzy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-6.219-8.56"/><path d="M12 8v4l2.5 2.5"/></svg>',
  sad: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M16 16s-1.5-2-4-2-4 2-4 2"/><line x1="9" y1="9" x2="9.01" y2="9"/><line x1="15" y1="9" x2="15.01" y2="9"/></svg>',
  tv: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="15" rx="2"/><polyline points="17 2 12 7 7 2"/></svg>',
  mute: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>',
  glasses: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="14" r="4"/><circle cx="18" cy="14" r="4"/><path d="M10 14h4"/><path d="M2 14V9a2 2 0 0 1 2-2"/><path d="M22 14V9a2 2 0 0 0-2-2"/></svg>',
  repeat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>',
  calendar: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>',
  sun_out: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="M20 12h2"/><path d="m19.07 4.93-1.41 1.41"/><path d="M15.947 12.65a4 4 0 0 0-5.925-4.128"/><path d="M13 22H7a5 5 0 1 1 4.9-6H13a3 3 0 0 1 0 6Z"/></svg>',
  bye: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>',
  sunrise: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v8"/><path d="m4.93 10.93 1.41 1.41"/><path d="M2 18h2"/><path d="M20 18h2"/><path d="m19.07 10.93-1.41 1.41"/><path d="M22 22H2"/><path d="m8 6 4-4 4 4"/><path d="M16 18a4 4 0 0 0-8 0"/></svg>',
  sunset: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 10V2"/><path d="m4.93 10.93 1.41 1.41"/><path d="M2 18h2"/><path d="M20 18h2"/><path d="m19.07 10.93-1.41 1.41"/><path d="M22 22H2"/><path d="m16 6-4 4-4-4"/><path d="M16 18a4 4 0 0 0-8 0"/></svg>',
  film: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="2" width="20" height="20" rx="2.18"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="2" y1="7" x2="7" y2="7"/><line x1="2" y1="17" x2="7" y2="17"/><line x1="17" y1="17" x2="22" y2="17"/><line x1="17" y1="7" x2="22" y2="7"/></svg>',
  smartphone: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="2" width="14" height="20" rx="2"/><line x1="12" y1="18" x2="12.01" y2="18"/></svg>',
  spark: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
  next: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 16 16 12 12 8"/><line x1="8" y1="12" x2="16" y2="12"/></svg>',
};

// 6 tableros 4x2 (7 frases completas y expresivas por vista + "MAS FRASES" = 42 frases reales)
const BOARDS = [
  {
    name: "Necesidades Básicas",
    shortName: "Básicas",
    top: [
      { id: "agua", label: "AGUA", phrase: "Por favor, ¿podrías traerme un vaso de agua fresca? Tengo bastante sed.", accent: "#0284c7", icon: "water" },
      { id: "ayuda", label: "AYUDA", phrase: "Por favor, necesito ayuda urgente en este momento, acércate cuando puedas.", accent: "#e11d48", icon: "help" },
      { id: "si", label: "SÍ", phrase: "Sí, claro que sí, estoy completamente de acuerdo con lo que propones.", accent: "#059669", icon: "yes" },
      { id: "no", label: "NO", phrase: "No, muchas gracias por preguntar, en este momento prefiero que no.", accent: "#d97706", icon: "no" },
    ],
    bottom: [
      { id: "bano", label: "BAÑO", phrase: "Disculpa, necesito que me ayudes a ir al baño cuando tengas un momento, por favor.", accent: "#0891b2", icon: "bath" },
      { id: "comida", label: "COMIDA", phrase: "Ya tengo algo de hambre, ¿podríamos preparar algo rico y ligero para comer?", accent: "#ea580c", icon: "food" },
      { id: "descansar", label: "DESCANSAR", phrase: "Me siento un poco cansado, prefiero recostarme y descansar tranquilo un momento.", accent: "#4f46e5", icon: "rest" },
      { id: "nav_1", label: "MÁS FRASES", phrase: "Ir a: Salud y Bienestar (2/6)", accent: "#059669", icon: "next", isNav: true },
    ],
  },
  {
    name: "Salud y Bienestar",
    shortName: "Salud",
    top: [
      { id: "dolor", label: "DOLOR", phrase: "Siento dolor y bastante incomodidad ahora mismo, por favor ven a revisarme.", accent: "#7c3aed", icon: "pain" },
      { id: "medicina", label: "MEDICINA", phrase: "Creo que ya es hora de mi medicamento, por favor ayúdame a tomarlo con agua.", accent: "#e11d48", icon: "meds" },
      { id: "posicion", label: "POSICIÓN", phrase: "Por favor, ayúdame a cambiar de postura porque ya estoy un poco incómodo así.", accent: "#0284c7", icon: "position" },
      { id: "medico", label: "MÉDICO", phrase: "Por favor llama al médico o a la enfermera para que me evalúen con calma.", accent: "#dc2626", icon: "doctor" },
    ],
    bottom: [
      { id: "respirar", label: "RESPIRAR", phrase: "Necesito que revisen mi respiración y me ayuden a incorporarme un poco mejor.", accent: "#0891b2", icon: "breath" },
      { id: "mareo", label: "MAREO", phrase: "Me siento un poco mareado y débil, prefiero quedarme quieto unos minutos.", accent: "#d97706", icon: "dizzy" },
      { id: "mejor", label: "MEJOR", phrase: "Muchas gracias por cuidarme tan bien, ya me siento mucho más aliviado y mejor.", accent: "#059669", icon: "better" },
      { id: "nav_2", label: "MÁS FRASES", phrase: "Ir a: Familia y Emociones (3/6)", accent: "#059669", icon: "next", isNav: true },
    ],
  },
  {
    name: "Familia y Emociones",
    shortName: "Familia",
    top: [
      { id: "hola", label: "HOLA", phrase: "¡Hola! Qué alegría enorme verte por aquí, acércate un momento para conversar.", accent: "#0284c7", icon: "hello" },
      { id: "gracias", label: "GRACIAS", phrase: "Muchas gracias de todo corazón por tu paciencia, tu cariño y toda tu ayuda.", accent: "#059669", icon: "thanks" },
      { id: "familia", label: "FAMILIA", phrase: "Quisiera llamar o hacer una videollamada con mi familia para saber cómo están.", accent: "#7c3aed", icon: "family" },
      { id: "tequiero", label: "TE QUIERO", phrase: "Quiero que sepas que te quiero muchísimo y agradezco siempre que estés conmigo.", accent: "#e11d48", icon: "love" },
    ],
    bottom: [
      { id: "feliz", label: "ALEGRÍA", phrase: "Hoy me siento de muy buen ánimo y feliz de compartir este momento contigo.", accent: "#0d9488", icon: "better" },
      { id: "triste", label: "ÁNIMO", phrase: "Hoy me siento un poco sensible y triste, solo necesito compañía y conversar un rato.", accent: "#6366f1", icon: "sad" },
      { id: "compania", label: "COMPAÑÍA", phrase: "Por favor, ¿te puedes quedar un ratito más aquí a mi lado haciéndome compañía?", accent: "#ea580c", icon: "call" },
      { id: "nav_3", label: "MÁS FRASES", phrase: "Ir a: Entorno y Confort (4/6)", accent: "#059669", icon: "next", isNav: true },
    ],
  },
  {
    name: "Entorno y Confort",
    shortName: "Entorno",
    top: [
      { id: "frio", label: "FRÍO", phrase: "Tengo bastante frío ahora mismo, por favor alcánzame una manta o un abrigo.", accent: "#2563eb", icon: "cold" },
      { id: "calor", label: "CALOR", phrase: "Hace bastante calor en la habitación, por favor abre la ventana o enciende ventilación.", accent: "#d97706", icon: "warm" },
      { id: "luz", label: "ILUMINACIÓN", phrase: "Por favor ajusta un poco la luz de la habitación porque me molesta la vista.", accent: "#ca8a04", icon: "light" },
      { id: "musica", label: "MÚSICA", phrase: "Me gustaría escuchar un poco de música tranquila para relajarme un rato, por favor.", accent: "#7c3aed", icon: "music" },
    ],
    bottom: [
      { id: "tv", label: "PANTALLA", phrase: "Por favor enciende la televisión o ponme algún programa interesante para distraerme.", accent: "#0284c7", icon: "tv" },
      { id: "silencio", label: "SILENCIO", phrase: "Por favor bajemos un poco el volumen y el ruido, necesito tranquilidad y silencio.", accent: "#475569", icon: "mute" },
      { id: "lentes", label: "LENTES", phrase: "Por favor ayúdame a limpiar o acomodar mis lentes porque estoy viendo borroso.", accent: "#0891b2", icon: "glasses" },
      { id: "nav_4", label: "MÁS FRASES", phrase: "Ir a: Conversación y Respuestas (5/6)", accent: "#059669", icon: "next", isNav: true },
    ],
  },
  {
    name: "Conversación y Respuestas",
    shortName: "Diálogo",
    top: [
      { id: "espera", label: "ESPERA", phrase: "Espera un momento, por favor, estoy eligiendo con calma lo que quiero decirte.", accent: "#0891b2", icon: "wait" },
      { id: "repite", label: "REPITE", phrase: "Disculpa, no alcancé a escucharte bien, ¿podrías repetírmelo un poco más despacio?", accent: "#4f46e5", icon: "repeat" },
      { id: "mas_tarde", label: "MÁS TARDE", phrase: "Ahora mismo prefiero descansar, mejor lo hacemos con más tranquilidad más tarde.", accent: "#d97706", icon: "calendar" },
      { id: "entiendo", label: "ENTIENDO", phrase: "Sí, te entiendo perfectamente, muchas gracias por tomarte el tiempo de explicármelo.", accent: "#059669", icon: "yes" },
    ],
    bottom: [
      { id: "hora", label: "HORA", phrase: "Por favor, ¿podrías decirme qué hora es y qué actividad tenemos pendiente ahora?", accent: "#0284c7", icon: "wait" },
      { id: "salir", label: "PASEO", phrase: "Me encantaría salir un momento a tomar aire fresco si el clima está agradable.", accent: "#16a34a", icon: "sun_out" },
      { id: "despedida", label: "HASTA LUEGO", phrase: "Muchas gracias por tu visita, cuídate muchísimo y espero volver a verte pronto.", accent: "#7c3aed", icon: "bye" },
      { id: "nav_5", label: "MÁS FRASES", phrase: "Ir a: Saludos y Ocio (6/6)", accent: "#059669", icon: "next", isNav: true },
    ],
  },
  {
    name: "Saludos y Ocio",
    shortName: "Saludos",
    top: [
      { id: "buenos_dias", label: "BUENOS DÍAS", phrase: "¡Buenos días! Espero que hayas amanecido muy bien y tengas un excelente día hoy.", accent: "#ea580c", icon: "sunrise" },
      { id: "buenas_tardes", label: "BUENAS TARDES", phrase: "¡Buenas tardes! Qué gusto enorme saludarte, cuéntame cómo te está yendo el día.", accent: "#d97706", icon: "sunset" },
      { id: "buenas_noches", label: "BUENAS NOCHES", phrase: "¡Buenas noches! Que descanses muy bien, gracias por hoy y hasta mañana.", accent: "#4f46e5", icon: "rest" },
      { id: "como_estas", label: "¿CÓMO ESTÁS?", phrase: "Hola, ¿cómo estás hoy? Cuéntame qué novedades tienes para conversar un buen rato.", accent: "#0284c7", icon: "hello" },
    ],
    bottom: [
      { id: "hacer_algo", label: "HACER ALGO", phrase: "¿Tienes ganas de hacer alguna actividad juntos para entretenernos y pasar el rato?", accent: "#059669", icon: "spark" },
      { id: "pelicula", label: "VER PELÍCULA", phrase: "Me encantaría ver una película o una serie juntos ahora, ¿cuál podríamos elegir?", accent: "#7c3aed", icon: "film" },
      { id: "mensajes", label: "MENSAJES", phrase: "Por favor, ¿podrías revisar mis mensajes en el celular o leerme las noticias del día?", accent: "#0891b2", icon: "smartphone" },
      { id: "nav_6", label: "MÁS FRASES", phrase: "Volver a: Necesidades Básicas (1/6)", accent: "#059669", icon: "next", isNav: true },
    ],
  },
];

const RING_CIRC = 2 * Math.PI * 22; // r=22 -> 138.23

const state = {
  boardIdx: 0,
  paused: false,
  mouseMode: false,
  heatmapOn: false,
  blinkClickOn: true,
  autoDwellOn: false,
  doubleBlinkPauseOn: true,
  lastDoubleBlinkSeq: null,
  calibrating: false,
  startingUp: true,
  dwellMs: 1150,
  cooldownMs: 1200,

  // Coordenadas normalizadas objetivo y suavizadas en UI
  targetX: 0.5,
  targetY: 0.5,
  dispX: 0.5,
  dispY: 0.5,
  faceDetected: false,
  eyesClosed: false,
  longBlink: false,
  closeProgress: 0,
  prevLongBlink: false,

  // Control de dwell-click y bloqueo mientras reproduce voz
  focusedId: null,
  focusStartAt: 0,
  lastTriggerAt: 0,
  isSpeaking: false,
  speechEndedAt: 0,
  lastSpokenPhrase: "",
  lastSpokenId: null,
  history: [],
};

// Referencias DOM
const rowTop = document.getElementById("row-top");
const rowBottom = document.getElementById("row-bottom");
const gazeCursor = document.getElementById("gaze-cursor");
const heatCanvas = document.getElementById("heatmap-canvas");
const heatCtx = heatCanvas.getContext("2d");

const faceDot = document.getElementById("face-dot");
const faceText = document.getElementById("face-text");
const modelTag = document.getElementById("model-tag");
const statFps = document.getElementById("stat-fps");
const statMs = document.getElementById("stat-ms");
const statCoords = document.getElementById("stat-coords");

const spokenPhraseEl = document.getElementById("spoken-phrase");
const voiceBars = document.getElementById("voice-bars");
const historyRow = document.getElementById("history-row");
const boardLabel = document.getElementById("board-label");

const btnBoard = document.getElementById("btn-board");
const btnCalibrate = document.getElementById("btn-calibrate");
const btnHeatmap = document.getElementById("btn-heatmap");
const btnMetrics = document.getElementById("btn-metrics");
const btnPause = document.getElementById("btn-pause");
const btnFullscreen = document.getElementById("btn-fullscreen");
const btnRepeat = document.getElementById("btn-repeat");

const drawer = document.getElementById("metrics-drawer");
const drawerBackdrop = document.getElementById("drawer-backdrop");
const btnCloseDrawer = document.getElementById("btn-close-drawer");
const rangeSmooth = document.getElementById("range-smooth");
const smoothVal = document.getElementById("smooth-val");
const rangeDwell = document.getElementById("range-dwell");
const dwellVal = document.getElementById("dwell-val");
const chkBlinkClick = document.getElementById("chk-blink-click");
const chkAutoDwell = document.getElementById("chk-auto-dwell");
const chkDoubleBlinkPause = document.getElementById("chk-double-blink-pause");
const selectCamera = document.getElementById("select-camera");
const chkCamEnhance = document.getElementById("chk-cam-enhance");
const chkMouseMode = document.getElementById("chk-mouse-mode");
const pauseBanner = document.getElementById("pause-banner");
const btnRestoreColab = document.getElementById("btn-restore-colab");
const btnClearHeatmap = document.getElementById("btn-clear-heatmap");
const btnClearCal = document.getElementById("btn-clear-cal");

const btnCamExpand = document.getElementById("btn-cam-expand");
const camModal = document.getElementById("cam-modal");
const camModalBackdrop = document.getElementById("cam-modal-backdrop");
const btnCamMinimize = document.getElementById("btn-cam-minimize");
const camModalPreview = document.getElementById("cam-modal-preview");
const camModalDot = document.getElementById("cam-modal-dot");
const camModalStatus = document.getElementById("cam-modal-status");
const camModalMeta = document.getElementById("cam-modal-meta");

const calOverlay = document.getElementById("cal-overlay");
const calIntro = document.getElementById("cal-intro");
const calCountdown = document.getElementById("cal-countdown");
const calStatus = document.getElementById("cal-status");
const calTarget = document.getElementById("cal-target");
const calRingProg = document.getElementById("cal-ring-progress");
const btnCancelCal = document.getElementById("btn-cancel-cal");
const startupOverlay = document.getElementById("startup-overlay");
const startupCountdownEl = document.getElementById("startup-countdown");
const startupRingProg = document.getElementById("startup-ring-progress");
const btnStartupNow = document.getElementById("btn-startup-now");
const btnStartupCal = document.getElementById("btn-startup-cal");
const toastEl = document.getElementById("toast");

let tileElements = new Map();
let audioCtx = null;
let activeAudio = null;
let speechWatchdog = null;
let calAbort = false;
let startupTimer = null;

/* ============================================================================
   RENDERIZADO DE TABLEROS Y AUDIO
   ============================================================================ */
function renderBoard() {
  const board = BOARDS[state.boardIdx];
  boardLabel.textContent = `${state.boardIdx + 1}/${BOARDS.length} · ${board.shortName || board.name}`;
  tileElements.clear();

  const buildTile = (item, idx) => {
    const el = document.createElement("button");
    el.type = "button";
    el.className = item.isNav ? "gaze-tile nav-tile tile-enter" : "gaze-tile tile-enter";
    el.dataset.id = item.id;
    el.style.setProperty("--tile-accent", item.accent);
    el.style.animationDelay = `${idx * 28}ms`;
    el.innerHTML = `
      <div class="tile-top">
        <div class="tile-icon-wrap">${ICON_SVG[item.icon]}</div>
        <div class="dwell-ring-wrap">
          <svg class="dwell-ring-svg" viewBox="0 0 56 56">
            <circle class="dwell-track" cx="28" cy="28" r="22"></circle>
            <circle class="dwell-arc" cx="28" cy="28" r="22"></circle>
          </svg>
          <span class="dwell-pct">0%</span>
        </div>
      </div>
      <div class="tile-body">
        <div class="tile-title">${item.label}</div>
        <div class="tile-phrase">${item.phrase}</div>
      </div>
      <div class="tile-bar-track"><div class="tile-bar-fill"></div></div>
    `;
    el.addEventListener("click", () => activateTile(item, el));
    tileElements.set(item.id, { item, el });
    return el;
  };

  rowTop.innerHTML = "";
  rowBottom.innerHTML = "";
  board.top.forEach((item, i) => rowTop.appendChild(buildTile(item, i)));
  board.bottom.forEach((item, i) => rowBottom.appendChild(buildTile(item, i + 4)));
  resetFocus();
}

function playChime(f1 = 587.33, f2 = 880) {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(f1, now);
    osc.frequency.exponentialRampToValueAtTime(f2, now + 0.09);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.11, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.22);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.24);
  } catch {
    // Audio opcional
  }
}

function markSpeechFinished() {
  if (speechWatchdog) {
    clearTimeout(speechWatchdog);
    speechWatchdog = null;
  }
  state.isSpeaking = false;
  state.speechEndedAt = performance.now();
  voiceBars.classList.remove("speaking");
}

function stopCurrentSpeech() {
  if (speechWatchdog) {
    clearTimeout(speechWatchdog);
    speechWatchdog = null;
  }
  if (activeAudio) {
    try {
      activeAudio.onended = null;
      activeAudio.onerror = null;
      activeAudio.pause();
      activeAudio.currentTime = 0;
    } catch {
      // Ignorar si ya se detuvo
    }
    activeAudio = null;
  }
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  state.isSpeaking = false;
  voiceBars.classList.remove("speaking");
}

function speakFallbackBrowser(text) {
  if (!("speechSynthesis" in window)) {
    markSpeechFinished();
    return;
  }
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  const voices = window.speechSynthesis.getVoices();
  const maleEs =
    voices.find((v) => /^es/i.test(v.lang) && /(alvaro|jorge|pablo|alex|diego|carlos|male)/i.test(v.name)) ||
    voices.find((v) => /es[-_]ES|es[-_]MX|es[-_]PE/i.test(v.lang)) ||
    voices.find((v) => /^es/i.test(v.lang));
  if (maleEs) utter.voice = maleEs;
  utter.lang = maleEs ? maleEs.lang : "es-ES";
  utter.rate = 0.94;
  utter.pitch = 0.88;
  state.isSpeaking = true;
  voiceBars.classList.add("speaking");
  utter.onend = () => markSpeechFinished();
  utter.onerror = (evt) => {
    if (evt && (evt.error === "canceled" || evt.error === "interrupted")) return;
    markSpeechFinished();
  };
  window.speechSynthesis.speak(utter);
}

function speakSpanish(text, tileId = null) {
  if (!text) return;
  stopCurrentSpeech();
  state.isSpeaking = true;
  voiceBars.classList.add("speaking");
  speechWatchdog = setTimeout(markSpeechFinished, 12000);

  const url = tileId
    ? `/static/audio/${encodeURIComponent(tileId)}.mp3`
    : `/api/tts?text=${encodeURIComponent(text)}`;

  const audio = new Audio(url);
  activeAudio = audio;
  audio.onended = () => {
    if (activeAudio === audio) {
      activeAudio = null;
      markSpeechFinished();
    }
  };
  audio.onerror = () => {
    if (activeAudio !== audio) return;
    activeAudio = null;
    speakFallbackBrowser(text);
  };
  audio.play().catch(() => {
    if (activeAudio !== audio) return;
    activeAudio = null;
    speakFallbackBrowser(text);
  });
}

function activateTile(item, el) {
  if (item.isNav) {
    state.lastTriggerAt = performance.now();
    state.boardIdx = (state.boardIdx + 1) % BOARDS.length;
    playChime(520, 740);
    renderBoard();
    showToast(`Tablero ${state.boardIdx + 1}/${BOARDS.length}: ${BOARDS[state.boardIdx].name}`);
    return;
  }

  const now = performance.now();
  state.lastTriggerAt = now;
  state.lastSpokenPhrase = item.phrase;
  state.lastSpokenId = item.id;

  spokenPhraseEl.textContent = item.phrase;
  playChime();
  speakSpanish(item.phrase, item.id);

  // Actualizar historial (ultimas 4 selecciones)
  const hora = new Date().toLocaleTimeString("es-PE", { hour: "2-digit", minute: "2-digit" });
  state.history.unshift(`${item.label} · ${hora}`);
  state.history = state.history.slice(0, 4);
  historyRow.innerHTML = state.history.map((h) => `<span class="history-chip">${h}</span>`).join("");

  // Pulso visual de confirmacion
  el.classList.add("activated");
  setTimeout(() => el.classList.remove("activated"), 520);
  resetFocus();
}

function resetFocus() {
  state.focusedId = null;
  state.focusStartAt = 0;
  gazeCursor.classList.remove("locked");
  tileElements.forEach(({ el }) => {
    el.classList.remove("focused");
    const arc = el.querySelector(".dwell-arc");
    const pct = el.querySelector(".dwell-pct");
    const bar = el.querySelector(".tile-bar-fill");
    if (arc) arc.style.strokeDashoffset = RING_CIRC;
    if (pct) pct.textContent = "0%";
    if (bar) bar.style.width = "0%";
  });
}

/* ============================================================================
   MAPA DE CALOR EN TIEMPO REAL
   ============================================================================ */
function resizeHeatmap() {
  heatCanvas.width = window.innerWidth;
  heatCanvas.height = window.innerHeight;
}

function stampHeatmap(px, py) {
  if (!state.heatmapOn) return;
  const grad = heatCtx.createRadialGradient(px, py, 2, px, py, 44);
  grad.addColorStop(0, "rgba(244, 63, 94, 0.14)");
  grad.addColorStop(0.5, "rgba(245, 158, 11, 0.07)");
  grad.addColorStop(1, "rgba(16, 185, 129, 0)");
  heatCtx.fillStyle = grad;
  heatCtx.beginPath();
  heatCtx.arc(px, py, 44, 0, Math.PI * 2);
  heatCtx.fill();
}

/* ============================================================================
   BUCLE PRINCIPAL 60 FPS (SUAVIZADO VISUAL + DWELL-CLICK + PARPADEO)
   ============================================================================ */
function animationTick(now) {
  const eyesPaused = state.eyesClosed && !state.mouseMode;
  const camModalOpen = Boolean(camModal && !camModal.classList.contains("hidden"));
  const uiInteractive =
    !state.paused &&
    !state.calibrating &&
    !state.startingUp &&
    !camModalOpen &&
    drawer.classList.contains("hidden");
  const trackingReady = (state.faceDetected || state.mouseMode) && !eyesPaused && uiInteractive;

  // Congela el cursor si cierra los ojos, sin rostro, en pausa, modal abierto o mientras habla la voz
  if (
    (state.faceDetected || state.mouseMode) &&
    !eyesPaused &&
    !state.paused &&
    !state.startingUp &&
    !state.isSpeaking &&
    !camModalOpen
  ) {
    const alpha = state.mouseMode ? 0.45 : 0.22;
    state.dispX += (state.targetX - state.dispX) * alpha;
    state.dispY += (state.targetY - state.dispY) * alpha;
  }

  const px = state.dispX * window.innerWidth;
  const py = state.dispY * window.innerHeight;
  gazeCursor.style.transform = `translate3d(${px}px, ${py}px, 0)`;
  gazeCursor.classList.toggle("dim", !trackingReady);

  // Esperar siempre a que termine de hablar el audio + 450 ms antes de volver a cargar o activar
  const inCooldown =
    state.isSpeaking ||
    now - state.speechEndedAt < 450 ||
    now - state.lastTriggerAt < state.cooldownMs;

  if (trackingReady) {
    stampHeatmap(px, py);

    // Determinar si la mirada cae sobre alguna de las 8 tarjetas (con histeresis magnetica 14 px)
    let hitEntry = null;
    for (const entry of tileElements.values()) {
      const rect = entry.el.getBoundingClientRect();
      if (px >= rect.left && px <= rect.right && py >= rect.top && py <= rect.bottom) {
        hitEntry = entry;
        break;
      }
    }
    if (!hitEntry && state.focusedId !== null) {
      const focusedEntry = tileElements.get(state.focusedId);
      if (focusedEntry) {
        const rect = focusedEntry.el.getBoundingClientRect();
        const pad = 14;
        if (px >= rect.left - pad && px <= rect.right + pad && py >= rect.top - pad && py <= rect.bottom + pad) {
          hitEntry = focusedEntry;
        }
      }
    }

    if (hitEntry && !inCooldown) {
      if (state.focusedId !== hitEntry.item.id) {
        resetFocus();
        state.focusedId = hitEntry.item.id;
        state.focusStartAt = now;
        hitEntry.el.classList.add("focused");
        gazeCursor.classList.add("locked");
      }

      const arc = hitEntry.el.querySelector(".dwell-arc");
      const pct = hitEntry.el.querySelector(".dwell-pct");
      const bar = hitEntry.el.querySelector(".tile-bar-fill");

      if (state.autoDwellOn) {
        const elapsed = now - state.focusStartAt;
        const ratio = Math.min(1, elapsed / state.dwellMs);
        if (arc) arc.style.strokeDashoffset = RING_CIRC * (1 - ratio);
        if (pct) pct.textContent = `${Math.round(ratio * 100)}%`;
        if (bar) bar.style.width = `${(ratio * 100).toFixed(1)}%`;
        if (ratio >= 1) {
          activateTile(hitEntry.item, hitEntry.el);
        }
      } else {
        // Modo Clic por Cierre Ocular (sin Toque de Midas): solo resalta sin autodisparar
        if (arc) arc.style.strokeDashoffset = RING_CIRC;
        if (pct) pct.textContent = "OK";
        if (bar) bar.style.width = "0%";
      }
    } else if (state.focusedId !== null) {
      resetFocus();
    }
  } else if (eyesPaused && state.focusedId !== null && uiInteractive && !inCooldown) {
    // Ojos cerrados sobre tarjeta enfocada: el anillo muestra el progreso del cierre (~0.42 s -> CLIC)
    const focusedEntry = tileElements.get(state.focusedId);
    if (focusedEntry && state.blinkClickOn) {
      const ratio = Math.min(1, Math.max(0, state.closeProgress));
      const arc = focusedEntry.el.querySelector(".dwell-arc");
      const pct = focusedEntry.el.querySelector(".dwell-pct");
      const bar = focusedEntry.el.querySelector(".tile-bar-fill");
      if (arc) arc.style.strokeDashoffset = RING_CIRC * (1 - ratio);
      if (pct) pct.textContent = `${Math.round(ratio * 100)}%`;
      if (bar) bar.style.width = `${(ratio * 100).toFixed(1)}%`;

      if (state.longBlink && !state.prevLongBlink) {
        activateTile(focusedEntry.item, focusedEntry.el);
      }
    }
  } else if (state.focusedId !== null && !eyesPaused) {
    resetFocus();
  }

  state.prevLongBlink = state.longBlink;
  requestAnimationFrame(animationTick);
}

/* ============================================================================
   CONEXION WEBSOCKET AL MOTOR OCULAR PYTHON
   ============================================================================ */
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/gaze`);

  ws.onmessage = (evt) => {
    const d = JSON.parse(evt.data);
    state.faceDetected = d.face_detected;
    state.eyesClosed = Boolean(d.blink);
    state.longBlink = Boolean(d.long_blink);
    state.closeProgress = typeof d.close_progress === "number" ? d.close_progress : 0;

    if (!state.mouseMode && !state.eyesClosed && !state.paused && !state.isSpeaking) {
      state.targetX = d.x;
      state.targetY = d.y;
    }

    // Telemetria en vivo: amarillo cuando los ojos estan cerrados/entrecerrados
    let dotClass = "status-dot ok";
    let statusLabel = "Rostro OK";
    if (!d.face_detected) {
      dotClass = "status-dot err";
      statusLabel = "Sin rostro";
    } else if (d.blink) {
      dotClass = "status-dot";
      statusLabel = "Ojos cerrados";
    }
    faceDot.className = dotClass;
    faceText.textContent = statusLabel;

    if (camModal && !camModal.classList.contains("hidden")) {
      camModalDot.className = dotClass;
      camModalStatus.textContent = statusLabel;
      camModalMeta.textContent = `${d.fps.toFixed(1)} FPS · ${d.cam_res || "960x720"} · Luz ${typeof d.face_luma === "number" ? d.face_luma.toFixed(0) : "--"} · ${d.model_label || ""}`;
    }

    if (d.model_label) modelTag.textContent = d.model_label;
    statFps.textContent = `${d.fps.toFixed(1)} FPS`;
    statMs.textContent = `${d.infer_ms.toFixed(2)} ms`;
    statCoords.textContent = `X ${d.x.toFixed(2)} · Y ${d.y.toFixed(2)}`;

    if (selectCamera && typeof d.camera_index === "number" && document.activeElement !== selectCamera) {
      selectCamera.value = String(d.camera_index);
    }
    if (btnClearCal && typeof d.has_saved_calibration === "boolean") {
      btnClearCal.disabled = !d.has_saved_calibration;
    }

    // Doble parpadeo intencional -> alterna pausa/reanudacion sin manos
    if (typeof d.double_blink_seq === "number") {
      if (state.lastDoubleBlinkSeq === null) {
        state.lastDoubleBlinkSeq = d.double_blink_seq;
      } else if (d.double_blink_seq > state.lastDoubleBlinkSeq) {
        state.lastDoubleBlinkSeq = d.double_blink_seq;
        if (
          state.doubleBlinkPauseOn &&
          !state.calibrating &&
          !state.startingUp &&
          drawer.classList.contains("hidden")
        ) {
          setPaused(!state.paused, "doble parpadeo");
        }
      }
    }
  };

  ws.onclose = () => {
    faceDot.className = "status-dot err";
    faceText.textContent = "Reconectando...";
    setTimeout(connectWebSocket, 1200);
  };
}

/* ============================================================================
   METRICAS REALES DE GOOGLE COLAB (DRAWER)
   ============================================================================ */
let colabBestR2 = null;

async function loadColabMetrics() {
  try {
    const res = await fetch("/api/metrics");
    const m = await res.json();
    if (!m || !m.best_model) return;

    const best = m.best_model;
    if (typeof best.r2_promedio === "number") {
      colabBestR2 = best.r2_promedio.toFixed(4);
      if (btnRestoreColab) {
        btnRestoreColab.textContent = `Restaurar Modelo Colab (R² ${colabBestR2})`;
      }
    }
    const kpiGrid = document.getElementById("colab-kpi-grid");
    kpiGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">R² Promedio (Test)</div>
        <div class="kpi-val accent">${best.r2_promedio.toFixed(4)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Error Medio Full HD</div>
        <div class="kpi-val">${best.error_medio_px.toFixed(1)} px</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Exactitud 6 Botones</div>
        <div class="kpi-val">${(m.communicator_6btn_accuracy_pct || 0).toFixed(1)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Latencia TFLite</div>
        <div class="kpi-val">${(m.tflite_ms || 0).toFixed(2)} ms</div>
      </div>
    `;

    const tbody = document.querySelector("#colab-models-table tbody");
    tbody.innerHTML = (m.all_models || [])
      .map(
        (row, i) => `
        <tr class="${i === 0 ? "winner" : ""}">
          <td>${row.modelo}</td>
          <td class="mono">${row.r2_promedio.toFixed(4)}</td>
          <td class="mono">${row.error_medio_px.toFixed(1)}</td>
          <td class="mono">${row.acierto_boton_160px_pct.toFixed(1)}%</td>
        </tr>
      `
      )
      .join("");
  } catch {
    // Opcional si no existe metricas JSON
  }
}

/* ============================================================================
   RECALIBRACION PRECISA EN VIVO (13 PUNTOS ESTRATEGICOS, ~20 SEGUNDOS)
   ============================================================================ */
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function runLiveCalibration() {
  if (state.calibrating) return;
  state.calibrating = true;
  calAbort = false;
  resetFocus();

  calOverlay.classList.remove("hidden");
  calIntro.classList.remove("hidden");
  calTarget.classList.add("hidden");
  calStatus.textContent = "Preparando calibración precisa (13 puntos)...";

  await fetch("/api/calibration/start", { method: "POST" });

  for (let c = 3; c >= 1; c--) {
    if (calAbort) return endCalibrationUI(true);
    calCountdown.textContent = String(c);
    await sleep(850);
  }

  calIntro.classList.add("hidden");
  calTarget.classList.remove("hidden");

  // 13 puntos estrategicos: centro + bordes + 4 cuadrantes centrados sobre las tarjetas 4x2
  const points = [
    [0.50, 0.50],
    [0.08, 0.09], [0.92, 0.09], [0.08, 0.91], [0.92, 0.91],
    [0.50, 0.09], [0.50, 0.91], [0.08, 0.50], [0.92, 0.50],
    [0.28, 0.23], [0.72, 0.23], [0.28, 0.77], [0.72, 0.77],
  ];
  const calCirc = 2 * Math.PI * 38;

  for (let i = 0; i < points.length; i++) {
    if (calAbort) return endCalibrationUI(true);
    const [xn, yn] = points[i];
    calTarget.style.left = `${xn * 100}%`;
    calTarget.style.top = `${yn * 100}%`;
    calRingProg.style.strokeDashoffset = calCirc;
    calStatus.textContent = `Punto ${i + 1} de ${points.length} — Fija la mirada en el círculo verde`;

    // Esperar brevemente si el rostro no esta visible antes de capturar este punto
    if (!state.faceDetected) {
      calStatus.textContent = `Punto ${i + 1} de ${points.length} — Ubica tu rostro frente a la cámara...`;
      const wait0 = performance.now();
      while (!state.faceDetected && performance.now() - wait0 < 3000) {
        if (calAbort) return endCalibrationUI(true);
        await sleep(60);
      }
      calStatus.textContent = `Punto ${i + 1} de ${points.length} — Fija la mirada en el centro del punto`;
    }

    // Pausa de 850 ms para estabilizar la mirada antes de capturar
    await sleep(850);
    if (calAbort) return endCalibrationUI(true);

    await fetch("/api/calibration/point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x_norm: xn, y_norm: yn }),
    });

    // Ventana de captura de 850 ms por punto con anillo de progreso
    const capDur = 850;
    const t0 = performance.now();
    while (performance.now() - t0 < capDur) {
      if (calAbort) return endCalibrationUI(true);
      const frac = Math.min(1, (performance.now() - t0) / capDur);
      calRingProg.style.strokeDashoffset = calCirc * (1 - frac);
      await sleep(30);
    }

    await fetch("/api/calibration/point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x_norm: null, y_norm: null }),
    });
  }

  calStatus.textContent = "Entrenando modelo personalizado...";
  const res = await fetch("/api/calibration/finish", { method: "POST" });
  const data = await res.json();
  endCalibrationUI(false);

  if (data.ok) {
    const rc = data.row_counts || {};
    showToast(`Calibrado · R² ${data.r2_cv.toFixed(3)} · Muestras (Arr:${rc.top ?? 0} / Med:${rc.mid ?? 0} / Abj:${rc.bottom ?? 0})`);
  } else {
    showToast(data.error || "No se pudo completar la calibración");
  }
}

async function endCalibrationUI(cancelled) {
  if (cancelled) {
    await fetch("/api/calibration/cancel", { method: "POST" }).catch(() => {});
    showToast("Calibración cancelada");
  }
  calOverlay.classList.add("hidden");
  state.calibrating = false;
}

function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toastEl.classList.add("hidden"), 3400);
}

/* ============================================================================
   EVENTOS DE CONTROLES Y ATAJOS DE TECLADO
   ============================================================================ */
btnBoard.addEventListener("click", () => {
  state.boardIdx = (state.boardIdx + 1) % BOARDS.length;
  renderBoard();
  showToast(`Tablero activo: ${BOARDS[state.boardIdx].name}`);
});

btnCalibrate.addEventListener("click", runLiveCalibration);
btnCancelCal.addEventListener("click", () => { calAbort = true; });

btnHeatmap.addEventListener("click", () => {
  state.heatmapOn = !state.heatmapOn;
  heatCanvas.classList.toggle("visible", state.heatmapOn);
  btnHeatmap.classList.toggle("active", state.heatmapOn);
});

btnMetrics.addEventListener("click", () => drawer.classList.remove("hidden"));
btnCloseDrawer.addEventListener("click", () => drawer.classList.add("hidden"));
drawerBackdrop.addEventListener("click", () => drawer.classList.add("hidden"));

function openCameraModal() {
  if (!camModal) return;
  resetFocus();
  camModalPreview.src = "/api/video_feed";
  camModal.classList.remove("hidden");
}

function closeCameraModal() {
  if (!camModal) return;
  camModal.classList.add("hidden");
  camModalPreview.removeAttribute("src");
}

btnCamExpand?.addEventListener("click", openCameraModal);
btnCamMinimize?.addEventListener("click", closeCameraModal);
camModalBackdrop?.addEventListener("click", closeCameraModal);

function setPaused(nextPaused, reason = "") {
  state.paused = Boolean(nextPaused);
  btnPause.classList.toggle("active", state.paused);
  document.getElementById("icon-pause").classList.toggle("hidden", state.paused);
  document.getElementById("icon-play").classList.toggle("hidden", !state.paused);
  pauseBanner.classList.toggle("hidden", !state.paused);
  resetFocus();
  fetch("/api/settings/paused", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paused: state.paused }),
  }).catch(() => {});
  playChime(state.paused ? 620 : 440, state.paused ? 380 : 720);
  const via = reason ? ` (${reason})` : "";
  showToast(state.paused ? `Seguimiento ocular en pausa${via}` : `Seguimiento ocular reanudado${via}`);
}

btnPause.addEventListener("click", () => {
  setPaused(!state.paused);
});

btnFullscreen.addEventListener("click", () => {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
});

btnRepeat.addEventListener("click", () => {
  if (state.lastSpokenPhrase) speakSpanish(state.lastSpokenPhrase, state.lastSpokenId);
});

rangeSmooth.addEventListener("input", () => {
  const pct = Number(rangeSmooth.value);
  smoothVal.textContent = `${pct}%`;
  fetch("/api/settings/smoothness", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ema_alpha: pct / 100 }),
  }).catch(() => {});
});

rangeDwell.addEventListener("input", () => {
  state.dwellMs = Number(rangeDwell.value);
  dwellVal.textContent = `${(state.dwellMs / 1000).toFixed(2)} s`;
});

chkBlinkClick.addEventListener("change", () => {
  state.blinkClickOn = chkBlinkClick.checked;
  showToast(state.blinkClickOn ? "Clic por cierre ocular (~0.45 s) activado" : "Clic por cierre ocular desactivado");
});

chkAutoDwell.addEventListener("change", () => {
  state.autoDwellOn = chkAutoDwell.checked;
  resetFocus();
  showToast(
    state.autoDwellOn
      ? "Activación automática por mirada fija (Dwell-click) activada"
      : "Solo activación por cierre ocular (sin clics al pasar la vista)"
  );
});

chkDoubleBlinkPause.addEventListener("change", () => {
  state.doubleBlinkPauseOn = chkDoubleBlinkPause.checked;
  showToast(state.doubleBlinkPauseOn ? "Pausa por doble parpadeo activada" : "Pausa por doble parpadeo desactivada");
});

chkCamEnhance.addEventListener("change", () => {
  const enabled = chkCamEnhance.checked;
  fetch("/api/settings/camera_enhance", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  })
    .then(() => showToast(enabled ? "Mejora óptica de cámara activada (HD + CLAHE)" : "Mejora óptica de cámara desactivada"))
    .catch(() => {});
});

chkMouseMode.addEventListener("change", () => {
  state.mouseMode = chkMouseMode.checked;
  showToast(state.mouseMode ? "Modo prueba con mouse activado" : "Seguimiento por cámara ocular activo");
});

btnRestoreColab.addEventListener("click", async () => {
  const res = await fetch("/api/calibration/restore", { method: "POST" });
  const d = await res.json();
  if (d.ok) {
    const tag = colabBestR2 ? ` (R² ${colabBestR2})` : "";
    showToast(`Modelo campeón de Google Colab restaurado${tag}`);
  }
});

btnClearCal.addEventListener("click", async () => {
  const res = await fetch("/api/calibration/clear", { method: "POST" });
  const d = await res.json();
  if (d.ok) {
    btnClearCal.disabled = true;
    showToast("Calibración guardada borrada · Listo para nuevo usuario (pulsa Calibrar 20 s)");
  }
});

selectCamera.addEventListener("change", async () => {
  const idx = Number(selectCamera.value);
  showToast(`Cambiando a Cámara ${idx}...`);
  try {
    const res = await fetch("/api/settings/camera", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_index: idx }),
    });
    const d = await res.json();
    if (d.ok) {
      showToast(`Cámara ${d.camera_index} activa`);
    } else {
      selectCamera.value = String(d.camera_index ?? 0);
      showToast(d.error || `No se detectó cámara en índice ${idx}`);
    }
  } catch {
    showToast("No se pudo cambiar la cámara");
  }
});

btnClearHeatmap.addEventListener("click", () => {
  heatCtx.clearRect(0, 0, heatCanvas.width, heatCanvas.height);
  showToast("Mapa de calor reiniciado");
});

window.addEventListener("mousemove", (e) => {
  if (!state.mouseMode) return;
  state.targetX = Math.min(1, Math.max(0, e.clientX / window.innerWidth));
  state.targetY = Math.min(1, Math.max(0, e.clientY / window.innerHeight));
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (state.calibrating) calAbort = true;
    else if (camModal && !camModal.classList.contains("hidden")) closeCameraModal();
    else drawer.classList.add("hidden");
  } else if (e.key === "Tab") {
    e.preventDefault();
    btnBoard.click();
  } else if (e.key === " " && !state.calibrating) {
    e.preventDefault();
    btnPause.click();
  } else if (e.key.toLowerCase() === "c" && !state.calibrating) {
    runLiveCalibration();
  } else if (e.key.toLowerCase() === "h") {
    btnHeatmap.click();
  } else if (e.key.toLowerCase() === "m") {
    drawer.classList.toggle("hidden");
  } else if (e.key.toLowerCase() === "t") {
    chkMouseMode.checked = !chkMouseMode.checked;
    chkMouseMode.dispatchEvent(new Event("change"));
  }
});

window.addEventListener("resize", resizeHeatmap);

/* ============================================================================
   CUENTA REGRESIVA INICIAL DE 10 SEGUNDOS AL ABRIR LA APP
   ============================================================================ */
function finishStartup(showActiveToast = true) {
  if (startupTimer) {
    clearInterval(startupTimer);
    startupTimer = null;
  }
  state.startingUp = false;
  startupOverlay.classList.add("hidden");
  resetFocus();
  if (showActiveToast) {
    showToast("Seguimiento ocular activo");
  }
}

function runStartupCountdown(seconds = 10) {
  const circ = 2 * Math.PI * 49; // 307.88
  let left = seconds;
  state.startingUp = true;
  startupOverlay.classList.remove("hidden");

  const updateView = () => {
    startupCountdownEl.textContent = String(left);
    const fracDone = (seconds - left) / seconds;
    startupRingProg.style.strokeDashoffset = circ * fracDone;
  };

  updateView();
  startupTimer = setInterval(() => {
    left -= 1;
    if (left <= 0) {
      finishStartup(true);
    } else {
      updateView();
    }
  }, 1000);
}

btnStartupNow.addEventListener("click", () => finishStartup(true));
btnStartupCal.addEventListener("click", () => {
  finishStartup(false);
  runLiveCalibration();
});

// Inicializacion
resizeHeatmap();
renderBoard();
loadColabMetrics();
connectWebSocket();
runStartupCountdown(10);
requestAnimationFrame(animationTick);
