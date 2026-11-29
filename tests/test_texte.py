from hrflow.texte import profil, recos_texte, vectoriser

OFFRES = {
    "1": "comptable cdi paris comptable",
    "2": "comptable cdi lyon",
    "3": "développeur paris",
    "4": "developpeur lyon",
    "5": "chauffeur livreur nuit",
    "6": "chauffeur poids lourd nuit",
}


def modele_texte():
    M, ids_offres, id_vers_ligne = vectoriser(OFFRES)
    return {"M": M, "ids_offres": ids_offres, "id_vers_ligne": id_vers_ligne}


def test_accents_et_cles_numeriques():
    modele = modele_texte()
    assert modele["ids_offres"] == [1, 2, 3, 4, 5, 6]  # "84" → 84
    # strip_accents : « développeur » et « developpeur » sont le même mot
    recos = recos_texte([3], modele, n=1)
    assert recos == [4]


def test_offre_la_plus_proche_et_jamais_vue():
    modele = modele_texte()
    recos = recos_texte([5], modele, n=3)
    assert recos[0] == 6
    assert 5 not in recos


def test_session_sans_texte():
    modele = modele_texte()
    assert profil([999], modele) is None
    assert recos_texte([999], modele) == []
