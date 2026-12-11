'use strict';
const cases = [
  {
    "key": "a_barn_by_the_river",
    "kind": "splicing",
    "title": "A barn by the river",
    "image": "A_barn_by_the_river.jpg",
    "mask": "A_barn_by_the_river_mask.png",
    "analysis": "The barn appears unusually bright and crisp against the softer landscape, with roofline haloing and overly uniform wood texture…",
    "diagnosis": "forgery",
    "featured": true,
    "width": 384,
    "height": 256
  },
  {
    "key": "the_sphinx_in_the_desert",
    "kind": "splicing",
    "title": "The Sphinx in the desert",
    "image": "The_Sphinx_in_the_desert.jpg",
    "mask": "The_Sphinx_in_the_desert_mask.png",
    "analysis": "The Sphinx has sharp cutout edges around its head and shoulders, with brighter, more uniform lighting than the surrounding dunes…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 384,
    "height": 256
  },
  {
    "key": "a_rhino_in_the_square",
    "kind": "splicing",
    "title": "A rhino in the square",
    "image": "A_rhino_in_the_square.jpg",
    "mask": "A_rhino_in_the_square_mask.png",
    "analysis": "The rhino has inconsistent lighting and softly blended edges. Its scale and placement do not align with the surrounding scene…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 384
  },
  {
    "key": "a_gray_fox_in_a_field",
    "kind": "splicing",
    "title": "A gray fox in a field",
    "image": "A_gray_fox_in_a_field.jpg",
    "mask": "A_gray_fox_in_a_field_mask.png",
    "analysis": "The fox’s fur has an unnatural metallic sheen, with overly flat lighting and weak shadows beneath its body. Haloing around the silhouette suggests poor blending…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 384,
    "height": 256
  },
  {
    "key": "an_alpine_lake",
    "kind": "splicing",
    "title": "An alpine lake",
    "image": "An_alpine_lake.jpg",
    "mask": "An_alpine_lake_mask.png",
    "analysis": "The foreground grass is unusually uniform and saturated, with edge blending artifacts and lighting that differs from the lake and mountains…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 384,
    "height": 256
  },
  {
    "key": "a_man_by_a_windmill",
    "kind": "splicing",
    "title": "A man by a windmill",
    "image": "A_man_by_a_windmill.jpg",
    "mask": "A_man_by_a_windmill_mask.png",
    "analysis": "The man has an unnaturally sharp silhouette and overly crisp clothing, with lighting that differs from the windmill and canal…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 384
  },
  {
    "key": "green_plush_toys",
    "kind": "copy-move",
    "title": "Green plush toys",
    "image": "Green_plush_toys.jpg",
    "mask": "Green_plush_toys_mask.png",
    "analysis": "The green plush toy has sharp edges, brighter lighting, and smoother texture than its neighbors…",
    "diagnosis": "forgery",
    "featured": true,
    "width": 472,
    "height": 386
  },
  {
    "key": "red_bell_peppers",
    "kind": "copy-move",
    "title": "Red bell peppers",
    "image": "Red_bell_peppers.jpg",
    "mask": "Red_bell_peppers_mask.png",
    "analysis": "One foreground pepper has unnaturally sharp edges, uniform lighting, and smoother skin than the surrounding peppers…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 491,
    "height": 409
  },
  {
    "key": "flyers_on_a_table",
    "kind": "copy-move",
    "title": "Flyers on a table",
    "image": "Flyers_on_a_table.jpg",
    "mask": "Flyers_on_a_table_mask.png",
    "analysis": "The right flyer has lighting and shadows that differ from the left, with misaligned edges and soft blending artifacts…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 581,
    "height": 416
  },
  {
    "key": "yellow_chairs",
    "kind": "copy-move",
    "title": "Yellow chairs",
    "image": "Yellow_chairs.jpg",
    "mask": "Yellow_chairs_mask.png",
    "analysis": "The middle chair’s backrest and seat appear unusually bright and smooth, with misaligned edges and inconsistent shading…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 379,
    "height": 462
  },
  {
    "key": "peppermint_tea_boxes",
    "kind": "copy-move",
    "title": "Peppermint tea boxes",
    "image": "Peppermint_tea_boxes.jpg",
    "mask": "Peppermint_tea_boxes_mask.png",
    "analysis": "One tea box has brighter, more uniform lighting, overly smooth packaging, and sharp edges that do not match the shelf perspective…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 341,
    "height": 349
  },
  {
    "key": "star_patterned_gift_boxes",
    "kind": "copy-move",
    "title": "Star patterned gift boxes",
    "image": "Star_patterned_gift_boxes.jpg",
    "mask": "Star_patterned_gift_boxes_mask.png",
    "analysis": "The altered area on the yellow gift box has distorted star patterns, blurred edges, and a smoother texture than the surrounding paper…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 466,
    "height": 277
  },
  {
    "key": "cake_and_orange",
    "kind": "inpainting",
    "title": "Cake and orange",
    "image": "Cake_and_orange.jpg",
    "mask": "Cake_and_orange_mask.png",
    "analysis": "The orange wedge appears unusually bright and glossy, with an overly uniform surface compared to its surroundings…",
    "diagnosis": "forgery",
    "featured": true,
    "width": 256,
    "height": 256
  },
  {
    "key": "a_camera_and_a_device",
    "kind": "inpainting",
    "title": "A camera and a device",
    "image": "A_camera_and_a_device.jpg",
    "mask": "A_camera_and_a_device_mask.png",
    "analysis": "The small device in the foreground has inconsistent lighting and sharp edges, with missing reflections and shadows…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 256
  },
  {
    "key": "a_rowboat_by_the_sea",
    "kind": "inpainting",
    "title": "A rowboat by the sea",
    "image": "A_rowboat_by_the_sea.jpg",
    "mask": "A_rowboat_by_the_sea_mask.png",
    "analysis": "The rowboat has sharply defined edges and an overly uniform surface, with inconsistent lighting and no convincing contact shadow on the dock…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 256
  },
  {
    "key": "a_stop_sign",
    "kind": "inpainting",
    "title": "A stop sign",
    "image": "A_stop_sign.jpg",
    "mask": "A_stop_sign_mask.png",
    "analysis": "The stop sign has unusually sharp edges, uniform lighting, and a smooth surface that does not match its outdoor surroundings…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 256
  },
  {
    "key": "an_orange_locomotive",
    "kind": "inpainting",
    "title": "An orange locomotive",
    "image": "An_orange_locomotive.jpg",
    "mask": "An_orange_locomotive_mask.png",
    "analysis": "The locomotive is unusually bright and saturated under the overcast sky, with haloing and blending artifacts along its roofline and cab…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 256
  },
  {
    "key": "pizza_on_plates",
    "kind": "inpainting",
    "title": "Pizza on plates",
    "image": "Pizza_on_plates.jpg",
    "mask": "Pizza_on_plates_mask.png",
    "analysis": "The pizza has sharp, haloed edges and overly bright lighting, while the crust and toppings appear smudged and airbrushed…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 256,
    "height": 256
  },
  {
    "key": "a_woman_in_an_orange_hat",
    "kind": "deepfake",
    "title": "A woman in an orange hat",
    "image": "A_woman_in_an_orange_hat.jpg",
    "mask": "A_woman_in_an_orange_hat_mask.png",
    "analysis": "The face has overly smooth skin, uneven illumination, and edge discontinuities along the jawline, with slight misalignment around the smile…",
    "diagnosis": "forgery",
    "featured": true,
    "width": 1024,
    "height": 768
  },
  {
    "key": "a_couple_indoors",
    "kind": "deepfake",
    "title": "A couple indoors",
    "image": "A_couple_indoors.jpg",
    "mask": "A_couple_indoors_mask.png",
    "analysis": "The woman’s face appears airbrushed and brighter than the dim surroundings, with edge discontinuities along the hairline and jaw…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 1024,
    "height": 768
  },
  {
    "key": "a_man_in_a_suit",
    "kind": "deepfake",
    "title": "A man in a suit",
    "image": "A_man_in_a_suit.jpg",
    "mask": "A_man_in_a_suit_mask.png",
    "analysis": "The face has overly smooth skin and a plastic sheen around the cheeks and nose, with blurred transitions along the jawline…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 682,
    "height": 1024
  },
  {
    "key": "a_pair_in_a_greenhouse",
    "kind": "deepfake",
    "title": "A pair in a greenhouse",
    "image": "A_pair_in_a_greenhouse.jpg",
    "mask": "A_pair_in_a_greenhouse_mask.png",
    "analysis": "The woman’s face has smoother skin than her neck, brighter illumination, and faint blending artifacts along the jawline and hairline…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 1024,
    "height": 1024
  },
  {
    "key": "three_women_in_black_and_white",
    "kind": "deepfake",
    "title": "Three women in black and white",
    "image": "Three_women_in_black_and_white.jpg",
    "mask": "Three_women_in_black_and_white_mask.png",
    "analysis": "The foreground woman’s face shows overly smooth skin around the eyes and unnatural eyelid detail, with discontinuities along the cheek and jawline…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 1024,
    "height": 768
  },
  {
    "key": "a_group_photo",
    "kind": "deepfake",
    "title": "A group photo",
    "image": "A_group_photo.jpg",
    "mask": "A_group_photo_mask.png",
    "analysis": "The woman’s face on the right shows overly smooth skin, inconsistent lighting, and blending artifacts along the jawline and hairline…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 1024,
    "height": 687
  },
  {
    "key": "an_umbrella_on_the_beach",
    "kind": "generation",
    "title": "An umbrella on the beach",
    "image": "An_umbrella_on_the_beach.jpg",
    "mask": "An_umbrella_on_the_beach_mask.png",
    "analysis": "The umbrella appears to float above the beach. Its handle is malformed and its connection to the shaft is unclear…",
    "diagnosis": "forgery",
    "featured": true,
    "width": 768,
    "height": 768
  },
  {
    "key": "a_green_convertible",
    "kind": "generation",
    "title": "A green convertible",
    "image": "A_green_convertible.png",
    "mask": "A_green_convertible_mask.png",
    "analysis": "Evidence highlights the malformed license plate, headlights, and bumper details, alongside inconsistent lighting and reflections on the car…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 512,
    "height": 512
  },
  {
    "key": "an_elderly_woman_with_a_teacup",
    "kind": "generation",
    "title": "An elderly woman with a teacup",
    "image": "An_elderly_woman_with_a_teacup.jpg",
    "mask": "An_elderly_woman_with_a_teacup_mask.png",
    "analysis": "The hands holding the teacup show indistinct, overlapping fingers and a misshapen thumb, with unnatural proportions…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 768,
    "height": 768
  },
  {
    "key": "an_opal_pendant",
    "kind": "generation",
    "title": "An opal pendant",
    "image": "An_opal_pendant.png",
    "mask": "An_opal_pendant_mask.png",
    "analysis": "Evidence covers the pendant and its chain connector, where flattened contours and uneven metal thickness suggest a structural inconsistency…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 512,
    "height": 512
  },
  {
    "key": "a_llama_with_three_ears",
    "kind": "generation",
    "title": "A llama with three ears",
    "image": "A_llama_with_three_ears.jpg",
    "mask": "A_llama_with_three_ears_mask.png",
    "analysis": "The extra ear on the image’s right has an unnatural shape, with irregular contours and blurred transitions into the surrounding fur…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 512,
    "height": 512,
    "raw_mask": "A_llama_with_three_ears_raw_mask.png",
    "mask_note": "Post-processed mask"
  },
  {
    "key": "an_old_bus_shelter",
    "kind": "generation",
    "title": "An old bus shelter",
    "image": "An_old_bus_shelter.jpg",
    "mask": "An_old_bus_shelter_mask.png",
    "analysis": "The roof sign contains garbled characters, with misaligned letters and inconsistent shapes…",
    "diagnosis": "forgery",
    "featured": false,
    "width": 768,
    "height": 768,
    "raw_mask": "An_old_bus_shelter_raw_mask.png",
    "mask_note": "Post-processed mask"
  },
  {
    "key": "a_graduation_photo",
    "kind": "mixed",
    "title": "A graduation photo",
    "image": "A_graduation_photo.png",
    "mask": "A_graduation_photo_mask.png",
    "diagnosis": "forgery",
    "analysis": "The woman’s face appears overly smooth, while the red bow and lapel rose show inconsistent lighting, edge blending, and shadows…",
    "featured": true,
    "width": 425,
    "height": 285,
    "analysis_note": "Analysis uses predicted-region crops."
  },
  {
    "key": "a_car_with_a_number_decal",
    "kind": "mixed",
    "title": "A car with a number decal",
    "image": "A_car_with_a_number_decal.png",
    "mask": "A_car_with_a_number_decal_mask.png",
    "diagnosis": "forgery",
    "analysis": "The wheels show structural and texture inconsistencies, while the “28” decal has unusually sharp edges that suggest digital insertion…",
    "featured": false,
    "width": 512,
    "height": 512,
    "analysis_note": "Analysis combines full-image and predicted-region crop responses."
  },
  {
    "key": "geese_on_a_pond",
    "kind": "mixed",
    "title": "Geese on a pond",
    "image": "Geese_on_a_pond.png",
    "mask": "Geese_on_a_pond_mask.png",
    "diagnosis": "forgery",
    "analysis": "Evidence covers the retouched water and the lower-right goose, whose sharp edges and missing wake appear inconsistent with the scene…",
    "featured": false,
    "width": 500,
    "height": 375
  },
  {
    "key": "penguins_in_shallow_water",
    "kind": "mixed",
    "title": "Penguins in shallow water",
    "image": "Penguins_in_shallow_water.png",
    "mask": "Penguins_in_shallow_water_mask.png",
    "diagnosis": "forgery",
    "analysis": "The foreground penguin shows mismatched lighting and haloing around its head, while the right penguin has overly smooth feathers and weak contact shadows…",
    "featured": false,
    "width": 384,
    "height": 256,
    "analysis_note": "Analysis uses predicted-region crops.",
    "credit": {
      "author": "Ben Tubby",
      "title": "Gentoo-Colony.jpg",
      "url": "https://commons.wikimedia.org/wiki/File:Gentoo-Colony.jpg",
      "license": "CC BY 2.0",
      "license_url": "https://creativecommons.org/licenses/by/2.0/",
      "modifications": "Penguin cropped, color matched, scaled, and composited into a CASIAv1+ image."
    }
  },
  {
    "key": "apples_at_a_fruit_stall",
    "kind": "mixed",
    "title": "Apples at a fruit stall",
    "image": "Apples_at_a_fruit_stall.png",
    "mask": "Apples_at_a_fruit_stall_mask.png",
    "diagnosis": "forgery",
    "analysis": "The upper-left fruit has inconsistent lighting and texture, while the lower-right apple appears unusually smooth with a misaligned highlight, suggesting duplication…",
    "featured": false,
    "width": 256,
    "height": 256,
    "analysis_note": "Analysis uses predicted-region crops."
  },
  {
    "key": "two_zebras_grazing",
    "kind": "real",
    "title": "Two zebras grazing",
    "image": "Two_zebras_grazing.jpg",
    "mask": "Two_zebras_grazing_mask.png",
    "analysis": "The zebras cast shadows consistent with the sunlight. Their proportions, coat textures, and surrounding terrain are coherent, with no visible compositing artifacts…",
    "diagnosis": "real",
    "featured": true,
    "width": 640,
    "height": 427
  },
  {
    "key": "a_man_in_a_flat_cap",
    "kind": "real",
    "title": "A man in a flat cap",
    "image": "A_man_in_a_flat_cap.jpg",
    "mask": "A_man_in_a_flat_cap_mask.png",
    "analysis": "The portrait shows natural skin texture, soft facial shadows, and coherent clothing folds. The blurred background is consistent with a shallow depth of field…",
    "diagnosis": "real",
    "featured": false,
    "width": 640,
    "height": 426
  },
  {
    "key": "a_red_motorcycle_by_the_beach",
    "kind": "real",
    "title": "A red motorcycle by the beach",
    "image": "A_red_motorcycle_by_the_beach.jpg",
    "mask": "A_red_motorcycle_by_the_beach_mask.png",
    "analysis": "The motorcycle’s chrome reflections and ground shadow are consistent with the daylight. Its proportions and the receding beachside background appear natural…",
    "diagnosis": "real",
    "featured": false,
    "width": 640,
    "height": 427
  },
  {
    "key": "orchids_on_a_dining_table",
    "kind": "real",
    "title": "Orchids on a dining table",
    "image": "Orchids_on_a_dining_table.jpg",
    "mask": "Orchids_on_a_dining_table_mask.png",
    "analysis": "The glassware reflections, flower stems, and soft shadows are physically plausible. Lighting and depth of field remain consistent across the dining scene…",
    "diagnosis": "real",
    "featured": false,
    "width": 640,
    "height": 427
  },
  {
    "key": "a_baseball_game",
    "kind": "real",
    "title": "A baseball game",
    "image": "A_baseball_game.jpg",
    "mask": "A_baseball_game_mask.png",
    "analysis": "The players have plausible poses and proportions, with consistent lighting and spatial relationships. The background figures recede naturally…",
    "diagnosis": "real",
    "featured": false,
    "width": 500,
    "height": 333
  },
  {
    "key": "a_couple_at_a_formal_event",
    "kind": "real",
    "title": "A couple at a formal event",
    "image": "A_couple_at_a_formal_event.jpg",
    "mask": "A_couple_at_a_formal_event_mask.png",
    "analysis": "The couple’s skin tones and clothing textures appear natural, with consistent shadows and proportions. Their edges and spatial relationship show no visible inconsistencies…",
    "diagnosis": "real",
    "featured": false,
    "width": 640,
    "height": 536
  }
]
;
const typeNames = {splicing:'Splicing', 'copy-move':'Copy-move', inpainting:'AI-inpainting', deepfake:'Deepfake', generation:'AI-generation', mixed:'Mixed forgery', real:'Photograph'};
const asset = name => window.TRACER_ASSETS?.[name] || `assets/${name}`;
const viewport = document.getElementById('case-viewport');
const track = document.getElementById('case-track');
const carousel = document.getElementById('case-carousel');
const counter = document.getElementById('case-counter');
const announcement = document.getElementById('carousel-announcement');
const playButton = document.getElementById('toggle-autoplay');
const playbackState = document.getElementById('playback-state');
const dots = document.getElementById('carousel-dots');
const dialog = document.getElementById('image-dialog');
const content = document.getElementById('dialog-content');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const INTERVAL = 4000;
const visibleCount = 1;
let activeFilter = 'all';
let selected = cases.filter(item => item.featured);
let index = 0, cursor = visibleCount, stepWidth = 0, animating = false;
// Autoplay is on from the first visit. Reduced motion removes the slide animation.
let userPaused = false, focused = false, inView = false;
let timer, transitionFallback, returnFocus, pointerStart, suppressClickUntil = 0;

function makeImage(file, alt, item) {
  const image = new Image();
  image.src = asset(file); image.alt = alt; image.draggable = false;
  image.decoding = 'async';
  if (item) { image.width = item.width; image.height = item.height; }
  return image;
}

let overlaySerial = 0;
function makeOverlay(item) {
  const namespace = 'http://www.w3.org/2000/svg';
  const node = (name, attributes = {}) => {
    const element = document.createElementNS(namespace, name);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, String(value)));
    return element;
  };
  const size = {x:0, y:0, width:item.width, height:item.height};
  const id = `evidence-overlay-${++overlaySerial}`;
  const svg = node('svg', {
    class:'prediction-overlay', viewBox:`0 0 ${item.width} ${item.height}`,
    width:item.width, height:item.height, preserveAspectRatio:'xMidYMid meet',
    role:'img', 'aria-label':`${item.title}, predicted anomaly evidence overlay`
  });
  const defs = node('defs');
  const mask = node('mask', {
    id, ...size, maskUnits:'userSpaceOnUse', maskContentUnits:'userSpaceOnUse',
    style:'mask-type:luminance'
  });
  // The selected binary mask defines the highlight. Display cleanup is labeled and raw masks remain accessible.
  mask.append(node('image', {...size, href:asset(item.mask), preserveAspectRatio:'none'}));
  defs.append(mask);
  svg.append(defs, node('image', {...size, href:asset(item.image)}), node('rect', {...size, fill:'#000', opacity:0.65}));
  const evidence = node('g', {mask:`url(#${id})`});
  evidence.append(node('image', {...size, href:asset(item.image)}), node('rect', {...size, fill:'#ff3030', opacity:0.78}));
  svg.append(evidence);
  return svg;
}

function makePair(item, enlarged = false) {
  const pair = document.createElement('div');
  pair.className = `${enlarged ? 'enlarged-pair' : 'case-pair'} evidence-pair`;
  pair.style.setProperty('--image-ratio', String(item.width / item.height));
  if (activeFilter === 'all' && !enlarged) {
    const caption = document.createElement('p');
    caption.className = 'evidence-type';
    caption.textContent = typeNames[item.kind];
    pair.append(caption);
  }
  for (let i = 0; i < 2; i++) {
    const figure = document.createElement('figure');
    const frame = document.createElement(enlarged ? 'div' : 'button');
    frame.className = enlarged ? 'enlarged-image' : 'case-image';
    frame.append(i === 0 ? makeImage(item.image, item.title, item) : makeOverlay(item));
    if (!enlarged) {
      frame.setAttribute('aria-label', `Enlarge ${item.title.toLowerCase()} and its predicted evidence overlay`);
      frame.addEventListener('click', () => {
        if (performance.now() < suppressClickUntil) return;
        showCase(item);
      });
    }
    figure.append(frame); pair.append(figure);
  }
  return pair;
}

function makeResponse(item, enlarged = false, raw = false) {
  const response = document.createElement('div');
  response.className = `case-response${enlarged ? ' enlarged-response' : ''}`;
  const diagnosis = document.createElement('p'); diagnosis.className = 'case-diagnosis';
  const result = document.createElement('strong');
  result.textContent = (item.diagnosis || 'forgery').toLowerCase();
  result.className = result.textContent === 'real' ? 'judgment-real' : 'judgment-forgery';
  diagnosis.append(result);
  const analysis = document.createElement('p'); analysis.className = 'case-analysis'; analysis.textContent = item.analysis;
  response.append(diagnosis, analysis);
  if (enlarged && item.credit) {
    const credit = document.createElement('p'); credit.className = 'response-source-note';
    const source = document.createElement('a'); source.href = item.credit.url;
    source.textContent = `${item.credit.title} by ${item.credit.author}`;
    source.target = '_blank'; source.rel = 'noopener noreferrer';
    const license = document.createElement('a'); license.href = item.credit.license_url;
    license.textContent = item.credit.license; license.target = '_blank'; license.rel = 'noopener noreferrer';
    credit.append('Image credit: ', source, ' · ', license, '. ', item.credit.modifications);
    response.append(credit);
  }
  if (item.raw_mask) {
    const note = document.createElement('p'); note.className = 'mask-processing-note';
    note.append(document.createTextNode(`${raw ? 'Raw prediction' : item.mask_note} · `));
    const toggle = document.createElement('button'); toggle.type = 'button';
    toggle.className = 'mask-version-toggle';
    toggle.textContent = raw ? 'View post-processed mask' : 'View raw prediction';
    toggle.addEventListener('click', () => showCase(item, !raw));
    note.append(toggle); response.append(note);
  }
  return response;
}

function makeCard(item, position) {
  const card = document.createElement('article');
  card.className = 'case-card'; card.dataset.key = item.key;
  card.setAttribute('role', 'group'); card.setAttribute('aria-roledescription', 'slide');
  card.setAttribute('aria-label', `${position + 1} of ${selected.length}. ${item.title}`);
  card.append(makePair(item), makeResponse(item));
  return card;
}

function renderTrack() {
  clearTimeout(transitionFallback); animating = false;
  carousel.dataset.mode = activeFilter === 'all' ? 'overview' : 'category';
  const fragment = document.createDocumentFragment();
  // Leading and trailing copies allow one-card steps through the wrap boundary.
  for (let i = -visibleCount; i < selected.length + visibleCount; i++) {
    const position = (i + selected.length) % selected.length;
    fragment.append(makeCard(selected[position], position));
  }
  track.replaceChildren(fragment); cursor = visibleCount + index;
  renderDots(); measure(); updateVisibility(); updateCounter(false); refreshPlayback();
}

function renderDots() {
  const fragment = document.createDocumentFragment();
  selected.forEach((item, position) => {
    const dot = document.createElement('button');
    dot.className = 'carousel-dot'; dot.dataset.index = String(position);
    dot.setAttribute('aria-label', `Show example ${position + 1} of ${selected.length}: ${item.title}`);
    dot.setAttribute('aria-controls', 'case-viewport');
    dot.title = item.title;
    dot.addEventListener('click', () => goTo(position));
    fragment.append(dot);
  });
  dots.replaceChildren(fragment);
}

function positionTrack(animate = false) {
  track.classList.toggle('is-moving', animate && !reducedMotion.matches);
  track.style.transform = `translate3d(${-cursor * stepWidth}px, 0, 0)`;
}
function measure() {
  stepWidth = (viewport.clientWidth + 20) / visibleCount;
  track.style.setProperty('--case-width', `${stepWidth - 20}px`);
  positionTrack(false);
}
function updateVisibility() {
  [...track.children].forEach((card, position) => {
    const shown = position >= cursor && position < cursor + visibleCount;
    card.inert = !shown; card.setAttribute('aria-hidden', String(!shown));
  });
}
function updateCounter(manual) {
  counter.textContent = `${index + 1} / ${selected.length}`;
  [...dots.children].forEach((dot, position) => dot.setAttribute('aria-current', String(position === index)));
  if (manual) announcement.textContent = `Example ${index + 1} of ${selected.length}. ${selected[index].title}.`;
}
function finishSlide() {
  if (!animating) return;
  clearTimeout(transitionFallback); animating = false;
  cursor = visibleCount + index; positionTrack(false);
  track.getBoundingClientRect(); // Commit the invisible wrap before the next transition.
  updateVisibility(); refreshPlayback();
}
function move(direction, manual = true) {
  goTo((index + direction + selected.length) % selected.length, manual, direction);
}
function goTo(nextIndex, manual = true, direction = 0) {
  if (animating) finishSlide();
  clearTimeout(timer);
  if (nextIndex === index) { refreshPlayback(); return; }
  cursor = direction ? cursor + direction : visibleCount + nextIndex;
  index = nextIndex; animating = true;
  updateVisibility(); updateCounter(manual); positionTrack(true);
  if (reducedMotion.matches) finishSlide();
  else transitionFallback = setTimeout(finishSlide, 650);
}
track.addEventListener('transitionend', event => { if (event.target === track && event.propertyName === 'transform') finishSlide(); });

function refreshPlayback() {
  clearTimeout(timer);
  const suspended = focused || !inView || document.hidden || dialog.open;
  const running = !userPaused && !suspended && !animating;
  carousel.dataset.playback = userPaused ? 'paused' : suspended ? 'suspended' : 'playing';
  playButton.querySelector('span').textContent = userPaused ? 'Play' : 'Pause';
  playButton.setAttribute('aria-label', userPaused ? 'Start automatic sliding' : 'Pause automatic sliding');
  playButton.title = playButton.getAttribute('aria-label');
  playButton.querySelector('path').setAttribute('d', userPaused ? 'M7 4l8 6-8 6z' : 'M7 5v10M13 5v10');
  playbackState.textContent = userPaused ? 'Manual browsing' : (focused || dialog.open) ? 'Paused while reading' : 'Auto · 4 s';
  if (running) timer = setTimeout(() => move(1, false), INTERVAL);
}
playButton.addEventListener('click', () => { userPaused = !userPaused; refreshPlayback(); });
document.getElementById('previous-case').addEventListener('click', () => move(-1));
document.getElementById('next-case').addEventListener('click', () => move(1));
document.querySelectorAll('[data-filter]').forEach(button => button.addEventListener('click', () => {
  document.querySelectorAll('[data-filter]').forEach(other => other.setAttribute('aria-pressed', String(other === button)));
  activeFilter = button.dataset.filter;
  selected = cases.filter(item => activeFilter === 'all' ? item.featured : item.kind === activeFilter);
  index = 0; renderTrack();
  announcement.textContent = `${selected.length} ${button.textContent.toLowerCase()}. ${selected[0].title}.`;
}));
viewport.addEventListener('focusin', () => { focused = true; refreshPlayback(); });
viewport.addEventListener('focusout', () => queueMicrotask(() => { focused = viewport.contains(document.activeElement); refreshPlayback(); }));
viewport.addEventListener('keydown', event => {
  if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  event.preventDefault(); viewport.focus({preventScroll:true}); move(event.key === 'ArrowRight' ? 1 : -1);
});
viewport.addEventListener('pointerdown', event => { pointerStart = {x:event.clientX, y:event.clientY}; });
viewport.addEventListener('pointercancel', () => { pointerStart = null; });
viewport.addEventListener('pointerup', event => {
  if (!pointerStart) return;
  const dx = event.clientX - pointerStart.x, dy = event.clientY - pointerStart.y; pointerStart = null;
  if (Math.abs(dx) > 45 && Math.abs(dx) > Math.abs(dy) * 1.4) {
    suppressClickUntil = performance.now() + 500;
    // Keep a touch swipe from leaving focus in the gallery and stopping autoplay.
    if (viewport.contains(document.activeElement)) document.activeElement.blur();
    move(dx < 0 ? 1 : -1);
  }
});
document.addEventListener('visibilitychange', refreshPlayback);
new IntersectionObserver(entries => { inView = entries[0].isIntersecting; refreshPlayback(); }, {threshold:0.15}).observe(viewport);
new ResizeObserver(() => { finishSlide(); measure(); }).observe(viewport);
reducedMotion.addEventListener('change', () => { finishSlide(); refreshPlayback(); });

function openDialog(title) {
  returnFocus = document.activeElement;
  document.getElementById('dialog-title').textContent = title;
  document.body.classList.add('modal-open'); dialog.showModal(); dialog.scrollTop = 0; refreshPlayback();
}
function showCase(item, raw = false) {
  const displayed = raw && item.raw_mask ? {...item, mask:item.raw_mask} : item;
  content.replaceChildren(makePair(displayed, true), makeResponse(item, true, raw));
  const title = raw ? 'Raw prediction' : activeFilter === 'all' ? typeNames[item.kind] : 'TRACER prediction';
  if (dialog.open) {
    document.getElementById('dialog-title').textContent = title;
    content.querySelector('.mask-version-toggle')?.focus({preventScroll:true});
  } else openDialog(title);
}
document.querySelectorAll('[data-figure]').forEach(button => button.addEventListener('click', () => {
  const key = button.dataset.figure, title = button.dataset.title || (key === 'overview' ? document.getElementById('overview-title').textContent : 'TRACER architecture');
  const scroller = document.createElement('div'); scroller.className = 'figure-scroller';
  scroller.append(makeImage(`${key}.png`, title)); content.replaceChildren(scroller); openDialog(title);
}));
document.getElementById('close-dialog').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {
  if (event.target !== dialog) return;
  const r = dialog.getBoundingClientRect();
  if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
});
dialog.addEventListener('close', () => {
  document.body.classList.remove('modal-open');
  // Restore a stable navigation control, so the closed image doesn't keep autoplay paused.
  if (returnFocus?.closest('.case-card')) dots.children[index]?.focus({preventScroll:true});
  else returnFocus?.focus({preventScroll:true});
  focused = viewport.contains(document.activeElement); refreshPlayback();
});

let copyTimer;
document.getElementById('copy-citation')?.addEventListener('click', async () => {
  const text = document.getElementById('citation-code').textContent, status = document.getElementById('copy-status');
  try {
    if (navigator.clipboard && isSecureContext) await navigator.clipboard.writeText(text);
    else {
      const box = document.createElement('textarea'); box.value = text; box.style.position = 'fixed'; box.style.opacity = '0';
      document.body.append(box); box.select(); const copied = document.execCommand('copy'); box.remove();
      if (!copied) throw Error('Copy unavailable');
    }
    status.textContent = 'Citation copied';
  } catch { status.textContent = 'Select the citation text to copy it.'; }
  status.classList.add('visible'); clearTimeout(copyTimer); copyTimer = setTimeout(() => status.classList.remove('visible'), 2500);
});
renderTrack();
