from agent_translator.document import check_markup
from agent_translator.offline import assemble, plan


def carry(markup, dictionary):
    needed, jobs = plan(markup)
    assert set(needed) == set(dictionary)
    result, guesses = assemble(jobs, dictionary)
    check_markup(markup, result)
    return result, guesses


def test_heading_phrase_keeps_its_bold():
    markup = "<g1>Set thy face</g1> – The seer turns."
    got = carry(
        markup,
        {
            "Set thy face –": "Pon tu rostro –",
            "Set thy face": "Pon tu rostro",
            "The seer turns.": "El vidente gira.",
        },
    )
    assert got == ("<g1>Pon tu rostro</g1> – El vidente gira.", 0)


def test_footnote_stays_with_its_sentence():
    markup = "It rained.<x1/> We left."
    got, guesses = carry(markup, {"It rained.": "Llovió.", "We left.": "Nos fuimos."})
    assert got in ("Llovió.<x1/> Nos fuimos.", "Llovió. <x1/>Nos fuimos.")
    assert guesses == 0


def test_abbreviations_do_not_end_a_sentence():
    needed, _ = plan("See e.g. Ezekiel and R. Yosi. Then stop.")
    assert needed == ["See e.g. Ezekiel and R. Yosi.", "Then stop."]


def test_list_number_is_set_aside():
    assert plan("14. Hiding of understanding")[0] == ["Hiding of understanding"]


def test_unfindable_phrase_is_counted_as_an_estimate():
    markup = "We saw the <g1>old</g1> house."
    result, guesses = carry(markup, {"We saw the old house.": "Vimos la casa antigua.", "old": "viejo"})
    assert guesses == 1
