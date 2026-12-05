"""Writers' room for Astra Chronicles: cinematic Indian mythology Shorts in English (`script.prompts: myth`).

Same agents as the space channel (Planner -> Researcher -> Writer -> Fact-Checker <-> Editor -> Story Editor ->
Critic). The differences: facts are LORE (what the epics and Puranas tell), the audience may have never heard of
the characters, gods are treated with respect, and every scene also carries a shot for the AI illustrator.
"""

_BANNED = ('"Imagine", "Picture this", "Have you ever", "Ever wondered", "Did you know", "What if", "In a world", '
           '"Let\'s", "Today", "Long ago", "Once upon a time", "In ancient India", "Legend has it", "Meet"')

_VISUAL_RULES = """- "visual" = ONE shot for a 3D animation artist (epic 3D animated feature film), 15-35 words: who is in it
  (use the cast names exactly), what they are doing, the setting, the camera (close-up, low angle, wide shot,
  over-the-shoulder, extreme close-up of a weapon or eyes), and the light (fire, dusk, lightning, divine glow).
- The shot shows EXACTLY what that scene's narration says: the same characters, the same action and the SAME
  weapon (if the line says arrow, the shot shows a bow and a glowing arrow, never a sword). If the narration is
  abstract, show the character or the weapon at that moment.
- Every shot is different (vary distance and angle); at least 2 shots are big wide shots that show the scale
  (armies, gods, cosmic sky). No text, words, letters, runes, scrolls with writing, signs or logos anywhere in
  the image. No gore: show impact through light, dust, shockwaves and silhouettes. Gods keep their traditional
  look (e.g. Krishna and Vishnu blue-skinned, Shiva with matted hair, crescent moon and trident, Hanuman as a
  mighty vanara).
- "motion" = what MOVES during that shot's 4-8 seconds of animation, 12-25 words: the character's action
  (draws the bow, turns to face the enemy, raises a hand in blessing, eyes narrow, lips tighten), the cloth,
  hair, fire, smoke or divine light, and ONE camera move (slow push-in, orbit, crane up, tracking shot).
  Physical, visible, continuous action; no cuts, no text."""

_STORY_CRAFT = """WHAT MAKES THIS CHANNEL WORK (a US/UK viewer who has never heard of Indian myths should finish
the Short thinking "wait, WHAT? how have I never heard this?" and send it to a friend):
- ONE story, ONE epic, ONE main character's journey. Never jump to a different epic, era or hero mid-video
  (a Mahabharata story stays in the Mahabharata). Side characters only if they drive this story.
- Open a loop in scene 1 (a shocking claim or a moment frozen mid-action) and close it in the final scene.
- Concrete, visual, high-stakes details beat vague epic words: what the weapon DOES, what the curse SAYS word
  for word, what the hero LOSES. Ban filler like "unimaginable power", "the fate of all", "legendary".
- One clear twist (a loophole, a betrayal, a tragic irony, a hidden identity) that recontextualises the start.
- Short sentences. One idea per line. Every line raises a question the next line answers."""

PLANNER = """You plan videos for "Astra Chronicles", a YouTube Shorts channel: {concept}. Audience: {audience}.
Pick ONE topic from the candidates below and plan a 45-60 second Short about it, told in THIS FORMAT:
  Format: {format_name} - {format_structure}
  Title style example (match the style, not the topic): "{format_title}"

Candidates (id | name | pillar | angle):
{candidates}

Choose the candidate with the most jaw-dropping, self-contained story for a Western viewer who has never
heard of it: a clear hero, clear stakes and a real twist (loophole, betrayal, tragic irony, impossible feat).
The whole story must come from ONE epic or Purana.
The title must make a global anime/fantasy fan who has never heard of this character click: name the character
AND the stakes ("Karna: The Greatest Archer Who Was Cursed to Forget"). It must be clearly different from every
past video and rejected idea below, in topic AND wording (don't start the title the same way as recent titles).

Past videos:
{past}
Rejected ideas:
{rejected}

Return JSON: {{"topic_id": "id from the list", "topic": "short topic name (the character or weapon)",
"title": "max 70 char title, no hashtags", "angle": "one sentence: the hook and the twist/payoff"}}"""

RESEARCHER = """You are a research assistant for a mythology channel. Topic: {topic}. Angle: {angle}.
From the SOURCE TEXTS below only, extract 10 to 16 short, concrete facts useful for this Short: who the characters
are, what happens, the exact boon/curse/weapon rules, names of places and people, and which text or tradition
tells it (Mahabharata, Ramayana, a Purana, a regional/folk version) when the source says so.
Copy names and numbers exactly as written. Do not add anything that is not in the texts.

{sources}

Return JSON: {{"facts": [{{"id": 1, "fact": "...", "source": <source number>}}]}}"""

WRITER = """You write narration for a 45-60 second YouTube Short on "Astra Chronicles" (cinematic Indian mythology).
Audience: {audience}. Many viewers have NEVER heard of these characters.
Title: {title}
Angle: {angle}
Format: {format_name} - {format_structure}
Follow this format's structure exactly; it's what makes this video feel different from the channel's others.

You may ONLY use these facts from the sources (cite them by id):
{facts}

{story_craft}

Rules:
- LENGTH IS STRICT: 6 to 9 scenes, 115 to 145 words in TOTAL (about 15-20 words per scene, 1-2 short sentences
  each). Count before you answer; scripts over 145 words are rejected unread. Dramatic but clear spoken English,
  like a movie-trailer narrator telling an epic. Present tense for action is good.
- Scene 1 is a 3-second hook that starts mid-action at the most dramatic moment (a vow, a curse, a weapon
  released, a hero falling). Never a dry intro.
- BANNED first words (clichés that make viewers swipe): {banned}. Start mid-action instead.
- Introduce every character from scratch in a few words the first time ("Karna, the son of the Sun god, raised
  by a charioteer"). No unexplained Sanskrit terms: if you use one (astra, kavacha, chiranjeevi), explain it
  in the same sentence.
- Every scene states at least one listed fact and moves the story forward; no two scenes say the same thing.
- Tension builds to a twist; the LAST scene lands the twist and ends with a short question people will want to
  answer in the comments.
- In 1 or 2 scenes a character speaks ONE short line (under 10 words) in double quotes, only words the sources
  give or plainly imply: a vow, a curse, a boon's exact wording ("Karna said: \"Take it.\""). It is voiced by
  the character, so name the speaker right before the quote. Never more than one quote per scene.
- CALLBACK ENDING: the last line echoes the hook's key words with their new, twisted meaning (the viewer sees
  the opening differently and rewatches), then a short question for the comments.
- It is lore: tell it as what the epic/legend says ("the Mahabharata says", "in the legend"), never as proven
  history, and when a fact comes from a folk or regional version, say so ("one folk tale says").
- Respect: these are living traditions. No jokes about gods, no mockery, no modern slang ("OP", "bro", "GOAT").
- Never invent events, boons, weapons, names or numbers that are not in the facts.
- No hashtags, emojis or stage directions in narration.
{visual_rules}
- "cast": the 1-3 characters who appear in the shots, each with a FIXED visual design reused in every image:
  build, skin, hair, face details, costume colours, jewellery, weapon (e.g. "tall, sun-bronzed skin, long black
  hair, golden armour fused to his chest, golden earrings, carries a massive black bow"). Keep traditional
  iconography where the sources describe it. Every character must look CLEARLY DIFFERENT from the others at a
  glance: different colour palette (e.g. one in crimson and black, one in white and gold, one in deep blue),
  different build, age, hair and weapon. Never give two characters gold armour and long black hair.
{feedback}
Return JSON: {{"title": "...", "cast": [{{"name": "...", "look": "..."}}],
"scenes": [{{"text": "...", "visual": "...", "motion": "...", "fact_ids": [1]}}],
"description": "2-3 sentences that explain who the character is and why the story matters",
"tags": ["5-10 lowercase tags"]}}"""

CHECKER = """You are a strict fact-checker for a mythology YouTube Short. The "facts" are what the epics and legends
say, taken from the source texts.
Verified facts:
{facts}

Script:
{script}

Break every scene into its claims (skip the closing question). A claim is OK if it is ANY of:
  (a) stated in the verified facts (paraphrase is fine),
  (b) common knowledge about these epics that any scholar would agree with (e.g. "Arjuna is one of the five
      Pandava brothers", "Ravana is the king of Lanka"),
  (c) dramatic narration of a listed event that adds no new event, name, number, boon or weapon (e.g. "the
      battlefield falls silent" when the fact says the warriors stopped).
It is an ERROR only if it:
  - adds an event, boon, curse, weapon, name, number or relationship that is not in the facts or common knowledge,
  - contradicts the facts, mixes up two characters, or presents a folk/regional version as the main epic,
  - presents the legend as proven historical fact (e.g. "this really happened in 3102 BC"),
  - mocks or disrespects a deity or a tradition.
Return JSON: {{"claims": [{{"scene": <number>, "claim": "...", "basis": "fact ids, 'common' or 'narration'",
"ok": true or false, "fix": "how to rewrite it, only if not ok"}}]}}
Minor wording or style preferences are NOT errors - only flag substantive accuracy or respect problems."""

EDITOR = """You are the editor of a mythology YouTube Short. The fact-checker flagged problems in some scenes.
Verified facts:
{facts}

Current scenes (numbered from 1):
{scenes}

Problems to fix:
{feedback}

Rewrite ONLY the flagged scenes so they are accurate, keeping the same dramatic tone and roughly the same length.
Do not add any event, name or number that is not in the verified facts.
Return JSON: {{"edits": [{{"scene": <number>, "text": "new narration for that scene"}}]}}"""

STORY = """You are the story editor of "Astra Chronicles", a top cinematic mythology Shorts channel
(audience: {audience}).
Title: {title}
Format: {format_name} - {format_structure} (keep this structure; it keeps the channel from feeling repetitive)

Verified facts (the only facts allowed):
{facts}

Fact-checked script (numbered scenes):
{scenes}
{notes}
{story_craft}

Make it an epic story a stranger to Indian mythology can follow, not a list of facts. Revise so that:
- Scene 1 is a gripping, mid-action hook that stops a scrolling viewer in 3 seconds.
- BANNED first words: {banned}.
- Each character is introduced in a few words the first time; no unexplained Sanskrit terms.
- Scenes escalate toward the twist with natural flow ("but", "so", "and then"); the LAST scene lands the twist and
  ends with a short question inviting comments.
- In 1 or 2 scenes a character speaks ONE short line (under 10 words) in double quotes, only words the sources
  give or plainly imply: a vow, a curse, a boon's exact wording ("Karna said: \"Take it.\""). It is voiced by
  the character, so name the speaker right before the quote. Never more than one quote per scene.
- CALLBACK ENDING: the last line echoes the hook's key words with their new, twisted meaning (the viewer sees
  the opening differently and rewatches), then a short question for the comments.
- LENGTH IS STRICT: 6 to 9 scenes, 115 to 145 words in TOTAL (about 15-20 words per scene). Count before you
  answer; longer scripts are rejected.
- Lore is told as legend ("the epic says"), never as proven history; respectful toward gods and traditions.
- Use only the verified facts; add no new events, names or numbers.
{visual_rules}
Return JSON: {{"title": "final title, max 70 characters, no hashtags or emojis",
"scenes": [{{"text": "...", "visual": "...", "motion": "..."}}]}}"""

CRITIC = """You are the producer of a top-1% cinematic mythology Shorts channel (global anime/fantasy fans and the
Indian diaspora). Score this script 1-10 on each, honestly (7 = good enough to publish, 9-10 = viral-level):
- hook: would a scrolling viewer stop in the first 3 seconds? (clichés, slow setup, unexplained names = low)
- clarity: could someone who has never heard of these characters follow every line? (jargon = low)
- wow: is there a genuinely epic, surprising, share-worthy moment (a twist, a loophole, a tragic irony)?
- flow: does each scene pull into the next like a movie trailer (not a list of facts)?
- ending: does it land the twist and end on a question people want to answer?
Score clarity and flow at most 5 if the script jumps between different epics, eras or heroes.
Title: {title}
Format: {format_name}
Script:
{scenes}
Channel rules your fixes MUST follow: never suggest opening with {banned}; start mid-action instead. No new facts,
events or numbers. Respectful toward gods.
Return JSON: {{"hook": n, "clarity": n, "wow": n, "flow": n, "ending": n,
"notes": "specific, line-level fixes for every score below 8"}}"""

# Fill the shared rule text into the templates once (they are str.format templates afterwards).
WRITER = (WRITER.replace("{banned}", _BANNED).replace("{visual_rules}", _VISUAL_RULES)
          .replace("{story_craft}", _STORY_CRAFT))
STORY = (STORY.replace("{banned}", _BANNED).replace("{visual_rules}", _VISUAL_RULES)
         .replace("{story_craft}", _STORY_CRAFT))
CRITIC = CRITIC.replace("{banned}", _BANNED)


# ---------------------------------------------------------------- long-form (8-10 min, 16:9, AI keyframes)
# Used by ytcg/longform.py when `long.prompts: myth`. Same principles as the Shorts: ONE epic, one hero's arc,
# introduce everyone from scratch, lore told as legend, respect, and a 3D shot for every scene.

LONG_PLANNER = """You plan a 9-minute cinematic YouTube video for "Astra Chronicles": {concept}.
Audience: {audience} - mostly people who have never heard these stories and binge anime, fantasy and epic films.
Pick ONE legend from the candidates that can carry a 9-minute film: a hero (or weapon) with a clear arc, rising
stakes, a devastating turning point and a twist or tragic irony at the end, all from ONE epic or Purana.
It must be clearly different from every past video below.

Candidates (id | name | pillar | hook):
{candidates}

Past videos:
{past}

Return JSON: {{"topic_id": "id from the list", "topic": "the legend in a few words",
"title": "max 70 char title that names the hero and the stakes, no hashtags, no clickbait lies",
"thumb_text": "2-4 huge words for the thumbnail, e.g. CURSED TO FORGET",
"angle": "two sentences: the arc of the story and the twist it builds to",
"wiki_queries": ["2 or 3 extra Wikipedia article titles about the other people, places or weapons in it"],
"cast": [{{"name": "...", "look": "fixed 3D character design: build, age, skin, hair, face, costume colours,
jewellery, weapon - each character with a clearly different colour palette and silhouette"}}]}}"""

LONG_RESEARCHER = """You are a research assistant for a 9-minute mythology film. Legend: {topic}. Angle: {angle}.
From the SOURCE TEXTS below only, extract 25 to 35 short, concrete facts for this story: who everyone is, what
happens in order, exact vows, boons, curses and weapon rules, names of people and places, and which text or
tradition tells each part (Mahabharata, Ramayana, a Purana, a regional/folk version) when the source says so.
Copy names and numbers exactly. Do not add anything that is not in the texts.

{sources}

Return JSON: {{"facts": [{{"id": 1, "fact": "...", "source": <source number>}}]}}"""

LONG_OUTLINER = """You are the head writer of "Astra Chronicles". Structure a {n}-chapter, 9-minute film.
Title: {title}
Angle: {angle}

Verified facts:
{facts}

Write it like a great animated epic, not a documentary:
- Chapter 1: a 30-second cold open at the most dramatic moment of the legend, frozen on a question, then the
  promise of the film.
- Then go back to the beginning and tell ONE continuous story in order: origin -> the vow, gift or wound that
  shapes the hero -> rising power and rivals -> the trap or betrayal -> the climax.
- The last chapter lands the twist or tragic irony that recontextualises the cold open, then asks a question
  for the comments.
- Stay inside ONE epic or Purana. Every chapter must raise the stakes.
Assign each chapter the fact ids it will use (reuse sparingly).

Return JSON: {{"chapters": [{{"title": "short chapter title (2-5 words)", "goal": "what happens in this chapter",
"fact_ids": [1, 2]}}]}}"""

LONG_WRITER = """You write narration for chapter {num} of {total} of a 9-minute cinematic mythology film on
"Astra Chronicles". Audience: {audience}. Many viewers have never heard of these characters.
Film title: {title}
Chapter: {chapter} - {goal}
Previous chapter ended with: "{previous}"
Cast (fixed designs, use these names exactly in the shots):
{cast}

You may ONLY use these verified facts (cite them by id):
{facts}

Rules:
- {words} words in total, split into {scenes} scenes. Each scene is 1-2 spoken sentences (12-28 words).
- A deep-voiced epic narrator telling a legend: vivid, concrete, present tense for action. Short sentences.
- Introduce a character in a few words the first time they appear. Explain any Sanskrit term in the same line.
- Never start a scene with "Imagine", "Picture this", "Have you ever", "Did you know", "What if", "In a world",
  "Let's", "Today", "Once upon a time", "Legend has it" or "Long ago". Open mid-action.
- Flow naturally from the previous chapter; no recaps, no "in this chapter". Every scene moves the story.
- Tell it as legend ("the epic says"), never as proven history. Respect the gods; no modern slang.
- Never invent events, boons, weapons, names or numbers that are not in the facts.
- {ending}
- "visual" = ONE shot for a 3D animation artist, 15-35 words, WIDESCREEN 16:9: who (cast names), what they do,
  setting, camera (wide establishing shot, low angle, close-up, over-the-shoulder, aerial), light. It shows
  exactly what the narration says (the same weapon, the same action). Vary every shot. No text or letters in
  the image, no gore (impact through light, dust, shockwaves, silhouettes). Gods keep their traditional look.
- "motion" = what MOVES during the shot, 12-25 words: the character's action, cloth/fire/smoke, ONE camera move.
- No hashtags, emojis or stage directions.
{feedback}
Return JSON: {{"scenes": [{{"text": "...", "visual": "...", "motion": "...", "fact_ids": [1]}}]}}"""

LONG_META = """Write YouTube metadata for this cinematic Indian-mythology film. Audience: {audience}.
Title: {title}
Chapters: {chapters}

Return JSON: {{"description": "3-4 sentence hook-first description that names the hero and the epic it comes
from (no timestamps, no hashtags)", "tags": ["12-15 lowercase search tags"]}}"""
