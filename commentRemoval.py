import re
compiler_markers = {"Bukhari": [r"قال\s+[اأ]بو\s+عبد\s+الله",
                                r"قال\s+البخار[يى]"],
                    "Muslim": [r"قال\s+مسلم",
                               r"قال\s+[اأ]بو\s+الحسين"],
                    "Tirmizi": [r"قال\s+[اأ]بو\s+ع[يى]س[يى]",
                                r"قال\s+الترمذ[يى]",
                                r"هذا حديث"],
                    "AbuDaud": [r"قال\s+[اأ]بو\s+داود"],
                    "Nesai": [r"قال\s+[اأ]بو\s+عبد\s+الرحمن",
                              r"قال\s+النسائ[يى]"],
                    "IbnMaja": [r"قال\s+ابن\s+ماج[هة]"]}

general_markers = [
    # Authenticity assessments
    r"هذا\s+حديث\s+(?:حسن|صحيح|غريب|ضعيف|منكر)",
    r"حديث\s+(?:حسن|صحيح|غريب|ضعيف)",
    r"اسناده\s+(?:صحيح|ضعيف|حسن)",
    # Jurisprudential commentary
    r"في\s+الباب\s+عن",
    r"العمل\s+عل[يى]\s+هذا",
    r"اختلف\s+اهل\s+العلم",
    r"قال\s+اهل\s+العلم",
    # Transmission analysis
    r"لا\s+نعرفه\s+الا",
    r"رو[يى]\s+هذا\s+الحديث",
    r"تابعه",
    r"رواه",]

HIGH_NOISE_GENERAL = {"تابعه", "رواه"}

def normalize_collection(text):
    return re.sub(r"[^a-z]", "", str(text).lower())

def clean_ws(text):
    return re.sub(r"\s+", " ", text).strip()

def compile_marker_regex(markers):
    # Capture core marker separately from optional leading conjunctions
    core = "|".join(f"(?P<m{i}>{m})" for i, m in enumerate(markers))
    return re.compile(r"(?:^|(?<=[\s،؛.؟!\"'()]))"
                      r"(?:[وف]\s*)?"
                      r"(?:" + core + r")"
                      r"(?=$|[\s،؛.؟!\"'()])")


compiler_regexes = {normalize_collection(k): compile_marker_regex(v)
                    for k, v in compiler_markers.items()}
general_regex = compile_marker_regex(general_markers)

def pick_split(text, regex, min_pos=0.35, high_noise_min_pos=0.60, mode="first"):
    n = len(text)
    valid = []
    for m in regex.finditer(text):
        # Start at the matched marker itself, not a leading و/ف
        core_span = next(
            (m.span(name) for name, val in m.groupdict().items() if val is not None),
            m.span(),)
        start = m.start()
        rel_pos = start / n
        # Canonical label without leading و/ف
        canonical = clean_ws(text[core_span[0] : core_span[1]])

        req_pos = (high_noise_min_pos
                   if canonical in HIGH_NOISE_GENERAL
                   else min_pos)
        if(rel_pos >= req_pos and text[:start].strip()):
            valid.append((start, canonical, rel_pos))

    if(not valid):
        return None
    return valid[0] if mode == "first" else valid[-1]


def split_row(row):
    raw_matn = row["Arabic_Matn_Stripped_Original"]
    base_comment = row["Arabic_Comment_Original"]
    col = normalize_collection(row["Collection"])

    if(not isinstance(raw_matn, str) or not raw_matn.strip()):
        return raw_matn, base_comment, False, None, None

    matn = clean_ws(raw_matn)
    c_regex = compiler_regexes.get(col)

    chosen = None
    if(c_regex is not None):
        chosen = pick_split(matn, c_regex, min_pos=0.0, mode="first")
    if(chosen is None):
        chosen = pick_split(matn, general_regex, min_pos=0.35, high_noise_min_pos=0.60, mode="last")

    if(chosen is None):
        return matn, base_comment, False, None, None

    start, marker_label, rel_pos = chosen
    extracted = matn[start:].strip()
    cleaned = matn[:start].strip()

    if(isinstance(base_comment, str) and base_comment.strip()):
        combined_comment = clean_ws(base_comment) + " " + extracted
    else:
        combined_comment = extracted

    return cleaned, combined_comment, True, marker_label, rel_pos