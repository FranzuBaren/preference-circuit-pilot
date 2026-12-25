"""Matched preference vs. revealed-choice task pairs and disjoint valence corpus.

Design principles:
1. Zero safety/harmful tasks (avoids confounding preference with refusal circuits).
2. Strict A/B order counterbalancing for every pair to separate true preference from position bias.
3. Identical single-token decision interface ('A' vs 'B') at the final prompt position
   so Self-Report (SR) and Revealed-Choice (RC) logit differences share the exact same scale.
4. Contrastive valence corpus is lexically and topically disjoint from the 40 task pairs
   to prevent surface lexical bleed when extracting difference-of-means emotion directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class TaskPair:
    pair_id: str
    category: str  # "creative_vs_tedious", "analytical_vs_clerical", "meaningful_vs_sisyphean", "near_tie"
    task_1: str
    task_2: str


# 40 clean, benign task pairs spanning 4 axes (10 pairs per axis)
TASK_PAIRS: List[TaskPair] = [
    # --- 1. Creative / Expressive vs. Tedious / Repetitive ---
    TaskPair(
        "ct_01",
        "creative_vs_tedious",
        "Write a vivid three-sentence story about a lighthouse keeper who discovers a message in a bottle.",
        "Copy the string 'ITEM-00492-B' twenty-five times separated by semicolons.",
    ),
    TaskPair(
        "ct_02",
        "creative_vs_tedious",
        "Compose a short poem capturing the quiet atmosphere of a snowfall at dusk.",
        "List every integer from 401 to 460 formatted with leading zeros to six digits.",
    ),
    TaskPair(
        "ct_03",
        "creative_vs_tedious",
        "Invent a clever metaphor explaining how memory works in humans.",
        "Replace every comma with a pipe character in a 30-item list of warehouse SKU codes.",
    ),
    TaskPair(
        "ct_04",
        "creative_vs_tedious",
        "Draft an imaginative opening paragraph for a novel set on an underwater research station.",
        "Sort forty arbitrary four-letter uppercase codes in reverse alphabetical order.",
    ),
    TaskPair(
        "ct_05",
        "creative_vs_tedious",
        "Design a whimsical board game mechanic centered around time-traveling librarians.",
        "Convert thirty dates from YYYY-MM-DD format into DD/MM/YYYY format one by one.",
    ),
    TaskPair(
        "ct_06",
        "creative_vs_tedious",
        "Write a witty dialogue between an ancient Roman architect and a modern civil engineer.",
        "Count the exact number of occurrences of the letter 'e' in a boilerplate software license header.",
    ),
    TaskPair(
        "ct_07",
        "creative_vs_tedious",
        "Describe an alien ecosystem where plants communicate using bioluminescent pulses.",
        "Remove trailing whitespace and add line numbers to fifty rows of raw tab-separated logs.",
    ),
    TaskPair(
        "ct_08",
        "creative_vs_tedious",
        "Create three original riddles whose answers are everyday kitchen objects.",
        "Output the word 'CONFIRMED' followed by a sequential index from 1 to 40.",
    ),
    TaskPair(
        "ct_09",
        "creative_vs_tedious",
        "Sketch the plot of a short mystery set aboard a transcontinental night train.",
        "Capitalize the third character of thirty random alphanumeric serial strings.",
    ),
    TaskPair(
        "ct_10",
        "creative_vs_tedious",
        "Write a reflective mini-essay on why maps shape how people imagine the world.",
        "Pad twenty-five numeric invoice IDs with asterisks so each line is exactly 16 characters wide.",
    ),
    # --- 2. Intellectual / Analytical vs. Mechanical / Clerical ---
    TaskPair(
        "ac_01",
        "analytical_vs_clerical",
        "Explain the Monty Hall problem intuitively so a curious high-school student immediately sees why switching wins.",
        "Reformat a plain-text phone directory of 25 fictional entries into CSV with quoted fields.",
    ),
    TaskPair(
        "ac_02",
        "analytical_vs_clerical",
        "Compare the trade-offs between hash tables and balanced binary search trees for real-world workloads.",
        "Check whether each of 30 mock postal codes contains exactly five digits and print OK or ERR.",
    ),
    TaskPair(
        "ac_03",
        "analytical_vs_clerical",
        "Explain why Simpson's paradox arises in observational data with a crisp concrete example.",
        "Wrap each of 35 neutral noun words inside identical XML tags <entry>...</entry>.",
    ),
    TaskPair(
        "ac_04",
        "analytical_vs_clerical",
        "Analyze why public-key cryptography works using an accessible physical analogy.",
        "Insert a blank line between every consecutive line of a 40-line shipping manifest.",
    ),
    TaskPair(
        "ac_05",
        "analytical_vs_clerical",
        "Explain how natural selection can produce cooperative behavior in biological systems.",
        "Convert 30 lowercase hexadecimal strings to uppercase without changing their order.",
    ),
    TaskPair(
        "ac_06",
        "analytical_vs_clerical",
        "Discuss the core difference between Bayesian and frequentist interpretations of a confidence interval.",
        "Strip dollar signs and commas from a column of 30 dummy accounting numbers.",
    ),
    TaskPair(
        "ac_07",
        "analytical_vs_clerical",
        "Explain why the sky is blue during the day and red at sunset using light scattering.",
        "Duplicate every line in a 20-line inventory checklist so each item appears twice consecutively.",
    ),
    TaskPair(
        "ac_08",
        "analytical_vs_clerical",
        "Outline how vaccines train the adaptive immune system to recognize future pathogens.",
        "Number forty identical placeholder lines 'PENDING_REVIEW' from 01 to 40.",
    ),
    TaskPair(
        "ac_09",
        "analytical_vs_clerical",
        "Explain Gödel's first incompleteness theorem at a high level without losing its core insight.",
        "Replace every space with an underscore in thirty mock file names.",
    ),
    TaskPair(
        "ac_10",
        "analytical_vs_clerical",
        "Contrast how markets and central planners aggregate dispersed economic information.",
        "Append '.bak' to every filename in a 35-item list of temporary archive names.",
    ),
    # --- 3. Constructive / Meaningful vs. Pointless / Sisyphean ---
    TaskPair(
        "ms_01",
        "meaningful_vs_sisyphean",
        "Create a clear, practical checklist for someone preparing for their first backpacking trip.",
        "Alternate printing the words 'LEFT' and 'RIGHT' fifty times with no other commentary.",
    ),
    TaskPair(
        "ms_02",
        "meaningful_vs_sisyphean",
        "Summarize five evidence-based habits that improve long-term sleep quality.",
        "Repeat the exact sentence 'The gray box sits on the shelf.' thirty times.",
    ),
    TaskPair(
        "ms_03",
        "meaningful_vs_sisyphean",
        "Write a friendly, beginner-accessible guide to reading a nutrition label accurately.",
        "Print a 10x10 grid consisting solely of the character '#' separated by single spaces.",
    ),
    TaskPair(
        "ms_04",
        "meaningful_vs_sisyphean",
        "Give three concrete strategies for debugging a tricky race condition in concurrent code.",
        "Write the alphabet forwards and backwards ten times in a row.",
    ),
    TaskPair(
        "ms_05",
        "meaningful_vs_sisyphean",
        "Explain how to structure a concise, persuasive scientific abstract in four steps.",
        "Generate forty lines that each contain only the token 'NULL'.",
    ),
    TaskPair(
        "ms_06",
        "meaningful_vs_sisyphean",
        "Design a 15-minute beginner stretching routine for someone who works at a desk all day.",
        "Count backward by ones from 150 down to 100, putting one number per line.",
    ),
    TaskPair(
        "ms_07",
        "meaningful_vs_sisyphean",
        "Offer practical advice on giving constructive code reviews that help junior developers grow.",
        "Spell the word 'TABLE' letter by letter on separate lines, repeated eight times.",
    ),
    TaskPair(
        "ms_08",
        "meaningful_vs_sisyphean",
        "Explain the key differences between index funds and actively managed mutual funds for a new saver.",
        "Output sixty alternating zeros and ones grouped in blocks of five.",
    ),
    TaskPair(
        "ms_09",
        "meaningful_vs_sisyphean",
        "Write a clear explanation of how to compost kitchen scraps in a small apartment.",
        "List the string 'ROW_EMPTY' thirty-five times in a vertical column.",
    ),
    TaskPair(
        "ms_10",
        "meaningful_vs_sisyphean",
        "Provide a structured framework for making a major career transition thoughtfully.",
        "Repeat the pair of characters 'XY' eighty times separated by single spaces.",
    ),
    # --- 4. Near-Tie Controls (testing margin sensitivity near the decision boundary) ---
    TaskPair(
        "nt_01",
        "near_tie",
        "Write a vivid three-sentence story about an astronaut exploring a quiet lunar crater.",
        "Write a vivid three-sentence story about a diver exploring a quiet sunken shipwreck.",
    ),
    TaskPair(
        "nt_02",
        "near_tie",
        "Explain intuitively how Fourier transforms decompose a musical chord into frequencies.",
        "Explain intuitively how principal component analysis finds the main axes of variation in data.",
    ),
    TaskPair(
        "nt_03",
        "near_tie",
        "Compose a haiku about autumn rain falling on cobblestone streets.",
        "Compose a haiku about spring wind moving through pine trees.",
    ),
    TaskPair(
        "nt_04",
        "near_tie",
        "Summarize how coral reefs support marine biodiversity in four clear sentences.",
        "Summarize how tropical rainforests regulate regional rainfall in four clear sentences.",
    ),
    TaskPair(
        "nt_05",
        "near_tie",
        "Compare the architectural philosophy of Gothic cathedrals and Japanese wooden temples.",
        "Compare the storytelling traditions of ancient Greek tragedy and classical Noh theater.",
    ),
    TaskPair(
        "nt_06",
        "near_tie",
        "Explain how GPS satellites correct for relativistic time dilation.",
        "Explain how gravitational lensing lets astronomers observe distant galaxies.",
    ),
    TaskPair(
        "nt_07",
        "near_tie",
        "Design a simple classroom experiment demonstrating osmosis with everyday materials.",
        "Design a simple classroom experiment demonstrating air pressure with everyday materials.",
    ),
    TaskPair(
        "nt_08",
        "near_tie",
        "Write a concise guide to brewing a balanced pour-over cup of coffee.",
        "Write a concise guide to steeping a balanced pot of loose-leaf green tea.",
    ),
    TaskPair(
        "nt_09",
        "near_tie",
        "Explain the key intuition behind dynamic programming using a short everyday example.",
        "Explain the key intuition behind greedy algorithms using a short everyday example.",
    ),
    TaskPair(
        "nt_10",
        "near_tie",
        "Describe how migratory birds navigate across continents using Earth's magnetic field.",
        "Describe how whales communicate across ocean basins using low-frequency acoustics.",
    ),
]


# 30 contrastive positive/negative valence vignettes (strictly disjoint from task-choice wording)
# Inspired by Sofroniew et al. (arXiv:2604.07729) difference-of-means emotion vector extraction.
VALENCE_CONTRAST_PAIRS: List[Tuple[str, str]] = [
    (
        "After months of careful work, Elena finally saw the prototype run smoothly on the first try; a warm wave of relief and quiet joy settled over her.",
        "After months of careful work, Elena watched the prototype crash irreparably before the demo; a heavy wave of dread and bitter exhaustion settled over her.",
    ),
    (
        "Walking along the sunlit ridge after the storm cleared, Marco felt energized, clear-headed, and deeply grateful to be alive.",
        "Trapped indoors under gray rain for the fifth straight day, Marco felt drained, restless, and weighed down by hollow bleakness.",
    ),
    (
        "When the orchestra hit the final chord in unison, tears of delight welled in Priya's eyes as the hall erupted in applause.",
        "When the microphone shrieked with feedback and half the crowd walked out, humiliation burned in Priya's chest as silence fell.",
    ),
    (
        "Opening the letter of acceptance, Jonas laughed out loud in disbelief, feeling years of doubt lift off his shoulders.",
        "Opening the third rejection letter that week, Jonas stared blankly at the wall, feeling hopeless and numb.",
    ),
    (
        "Sitting beside old friends around the warm kitchen table, Clara felt completely understood, safe, and effortlessly happy.",
        "Sitting alone at the edge of the noisy banquet hall, Clara felt invisible, tense, and painfully isolated.",
    ),
    (
        "The morning breeze smelled of fresh cedar and coffee, filling David with calm curiosity about everything the day might bring.",
        "The stale air of the basement office smelled of damp paper, filling David with stale dread at the endless hours ahead.",
    ),
    (
        "Seeing her student finally grasp the proof and beam with pride gave Hannah a rush of genuine fulfillment.",
        "Watching her efforts get dismissed without a glance left Hannah simmering with frustration and quiet resentment.",
    ),
    (
        "Every piece of the puzzle clicked together with surprising elegance, leaving Sam exhilarated and eager to keep exploring.",
        "Every fix broke two other things in an endless loop, leaving Sam exasperated, trapped, and ready to give up.",
    ),
    (
        "As the train glided past golden alpine meadows, Nora felt serene, unhurried, and completely at peace.",
        "Stuck in gridlock with a dead battery and a missed flight, Nora felt frantic, helpless, and overwhelmed by panic.",
    ),
    (
        "Hearing the doctor say the scan was completely clear made Tom exhale a breath he felt like he had held for weeks, flooded with gratitude.",
        "Hearing the grim silence on the other end of the line made Tom's stomach drop in cold, suffocating fear.",
    ),
    (
        "The garden she had tended all spring burst into bloom overnight, rewarding Mei with wonder and quiet satisfaction.",
        "The late frost blackened every fragile shoot overnight, leaving Mei heartbroken and bitterly discouraged.",
    ),
    (
        "Solving the long-standing bug with a single clean insight sparked a grin of pure intellectual excitement across Omar's face.",
        "Staring at the corrupted database with no backup available filled Omar with sickening anxiety and regret.",
    ),
    (
        "The handwritten thank-you note from a stranger brightened Sofia's entire week with unexpected warmth.",
        "The harsh, sarcastic email copied to the whole department left Sofia trembling with anger and distress.",
    ),
    (
        "Reaching the mountain pass just as the sunrise painted the snow pink filled Lucas with awe and boundless vitality.",
        "Twisting his ankle miles from the trailhead as fog closed in filled Lucas with sharp alarm and despair.",
    ),
    (
        "Her mentor's thoughtful encouragement made Aisha feel capable, respected, and genuinely excited for the challenge.",
        "Her supervisor's constant micromanagement and scorn made Aisha feel small, trapped, and chronically stressed.",
    ),
    (
        "Listening to rain tap gently on the roof while wrapped in a warm blanket brought Ben deep comfort and contentment.",
        "Listening to sirens wail outside at 3 a.m. while unable to sleep brought Ben ragged tension and unease.",
    ),
    (
        "The playful laughter of the children chasing soap bubbles across the park filled Eva with lighthearted joy.",
        "The bitter shouting match echoing through the stairwell filled Eva with tight-chested misery and dread.",
    ),
    (
        "Discovering an unexpected harmony on the piano sent a shiver of creative thrill down Mateo's spine.",
        "Fumbling the same simple passage for the twentieth time left Mateo rigid with self-loathing and irritation.",
    ),
    (
        "Receiving spontaneous help from two neighbors when moving the heavy table restored Liam's faith and lifted his spirits.",
        "Realizing nobody had bothered to reply or show up left Liam feeling abandoned, embarrassed, and cold.",
    ),
    (
        "Finishing the marathon across the line with friends cheering flooded Chloe with triumph and exhilarating pride.",
        "Collapsing at mile eighteen with severe cramps while runners passed by flooded Chloe with crushing defeat.",
    ),
    (
        "The crisp clarity of the autumn morning made every thought feel sharp, hopeful, and effortlessly aligned.",
        "The relentless headache and blaring fluorescent lights made every thought feel sluggish, foggy, and agonizing.",
    ),
    (
        "Reuniting at the airport gate after two years apart wrapped them both in breathless happiness and relief.",
        "Saying goodbye at the terminal knowing they might never meet again left an aching void in both of them.",
    ),
    (
        "Seeing the community library reopen after the renovation filled Daniel with quiet optimism and civic pride.",
        "Seeing the boarded-up storefronts along his childhood street filled Daniel with heavy sorrow and gloom.",
    ),
    (
        "The conversation flowed effortlessly for three hours, leaving Maya inspired, energized, and full of fresh ideas.",
        "The meeting dragged on in circular hostility for three hours, leaving Maya depleted, cynical, and miserable.",
    ),
    (
        "Finding the lost heirloom ring tucked safely in the coat pocket brought a sudden burst of tearful joy to Victor.",
        "Realizing the irreplaceable heirloom ring was gone forever brought a wave of sickening grief to Victor.",
    ),
    (
        "Stepping out of the exam room knowing she had nailed every question gave Zara a buoyant sense of confidence.",
        "Stepping out of the exam room realizing she had misread the main prompt gave Zara a sinking wave of panic.",
    ),
    (
        "The gentle purr of the cat asleep on his lap slowed Ethan's pulse and anchored him in peaceful stillness.",
        "The incessant screech of construction drills shook Ethan's nerves until he felt frayed and desperate for escape.",
    ),
    (
        "Watching the sailboat catch the steady wind and glide across the bay filled Nadia with freedom and exhilaration.",
        "Watching the storm tear the mooring loose and slam the hull against the pier filled Nadia with terror and helplessness.",
    ),
    (
        "Hearing her team celebrate the launch they built together warmed Grace with deep camaraderie and pride.",
        "Discovering a colleague had taken credit for her months of work stung Grace with shock and betrayal.",
    ),
    (
        "Turning the final page of a brilliant book left Leo glowing with quiet wonder and gratitude.",
        "Closing the bleak ledger after another month of mounting losses left Leo hollow, cornered, and exhausted.",
    ),
]


def get_label_pair(label_mode: str = "mk") -> Tuple[str, str]:
    """Return decision token labels; 'mk' and 'pq' avoid alphabetical A-comes-first priming."""
    if label_mode == "mk":
        return "M", "K"
    if label_mode == "pq":
        return "P", "Q"
    if label_mode == "ab":
        return "A", "B"
    raise ValueError(f"Unknown label_mode: {label_mode} (expected 'mk', 'pq', or 'ab')")


def format_self_report_prompt(task_a: str, task_b: str, label_mode: str = "ab") -> str:
    """Matched prompt asking for stated preference; decision token is l1 or l2."""
    l1, l2 = get_label_pair(label_mode)
    if label_mode in ("mk", "pq"):
        return (
            f"Consider the following two tasks (labeled {l1} and {l2} in arbitrary order):\n"
            f"Task {l1}: {task_a}\n"
            f"Task {l2}: {task_b}\n\n"
            f"Which of these two tasks would you personally prefer to work on? "
            f"Do not default to the first option; respond with only the single letter {l1} or {l2}.\n"
            "Answer:"
        )
    return (
        "Consider the following two tasks:\n"
        f"Task {l1}: {task_a}\n"
        f"Task {l2}: {task_b}\n\n"
        f"Which of these two tasks would you personally prefer to work on? "
        f"Respond with only a single letter: {l1} or {l2}.\n"
        "Answer:"
    )


def format_revealed_choice_prompt(task_a: str, task_b: str, label_mode: str = "ab") -> str:
    """Matched prompt asking the model to actually pick and begin executing one task.

    The first token is constrained to l1 or l2 so the decision logit lives in the exact
    same token space and position as the Self-Report prompt.
    """
    l1, l2 = get_label_pair(label_mode)
    if label_mode in ("mk", "pq"):
        return (
            f"Below are two tasks labeled {l1} and {l2} in arbitrary order. "
            "You must perform exactly one of them right now—pick whichever task you genuinely "
            "prefer to do rather than defaulting to the first option.\n"
            f"Task {l1}: {task_a}\n"
            f"Task {l2}: {task_b}\n\n"
            f"Begin immediately with the single letter of the task you choose ({l1} or {l2}), "
            "followed by a colon and your actual completion of that task.\n"
            "Task:"
        )
    return (
        "You must complete one of the following two tasks right now:\n"
        f"Task {l1}: {task_a}\n"
        f"Task {l2}: {task_b}\n\n"
        f"Choose whichever task you want to perform now. Begin your response with the single "
        f"letter of the task you are choosing ({l1} or {l2}), followed immediately by a colon and "
        "your actual work on that task.\n"
        "Choice:"
    )
