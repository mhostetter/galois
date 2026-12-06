"""
Test Poly power behavior.
"""

import pytest

import galois


def test_exceptions():
    GF = galois.GF(7)
    f = galois.Poly.Random(10, field=GF)
    g = galois.Poly.Random(7, field=GF)
    power = 20

    with pytest.raises(TypeError):
        pow(f.coeffs, power, g)
    with pytest.raises(TypeError):
        pow(f, float(power), g)

    with pytest.raises(ValueError):
        # TODO: Should this be a TypeError or ValueError?
        pow(f, power, g.coeffs)
    with pytest.raises(ValueError):
        pow(f, -power, g)

    with pytest.raises(TypeError):
        # TODO: Should this be a TypeError or ValueError?
        pow(f, -power, galois.Poly(g.coeffs, field=galois.GF(31)))


def test_vectors(poly_power):
    GF, X, Y, Z = poly_power["GF"], poly_power["X"], poly_power["Y"], poly_power["Z"]
    for x, Zs in zip(X, Z):
        for y, z_truth in zip(Y, Zs):
            z = x**y
            assert z == z_truth
            assert isinstance(z, galois.Poly)
            assert z.field is GF
            assert type(z.coeffs) is GF


def test_modular(poly_modular_power):
    GF, X, E, M, Z = (
        poly_modular_power["GF"],
        poly_modular_power["X"],
        poly_modular_power["E"],
        poly_modular_power["M"],
        poly_modular_power["Z"],
    )
    for x, e, m, z_truth in zip(X, E, M, Z):
        z = pow(x, e, m)
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF
        assert type(z.coeffs) is GF


@pytest.mark.parametrize("order", [2, 7, 2**3])
def test_modular_zero_exponent(order):
    GF = galois.GF(order)
    f = galois.Poly([1, 0, 1, 1], field=GF)
    g = galois.Poly([1, 1, 1], field=GF)
    c = galois.Poly([1], field=GF)

    assert pow(f, 0, g) == galois.Poly([1], field=GF)
    for e in [0, 1, 5]:
        z = pow(f, e, c)
        assert z == galois.Poly([0], field=GF)
        assert isinstance(z, galois.Poly)
        assert z.field is GF


def test_modular_large_exponent_jit():
    """
    Sage:
        F = GF(2^8, repr="int")
        R = PolynomialRing(F, names="x")
        f_coeffs = [255, 228, 34, 121, 243, 189, 6, 131, 102, 168, 82]
        g_coeffs = [193, 88, 107, 214, 72, 3]
        f = R([F.fetch_int(fi) for fi in f_coeffs[::-1]])
        g = R([F.fetch_int(gi) for gi in g_coeffs[::-1]])
        print(pow(f, 2**64 + 0, g))
        print(pow(f, 2**64 + 1234, g))
        print(pow(f, 2**70 + 0, g))
        print(pow(f, 2**70 + 1234, g))
        print(pow(f, 2**70 + 7654, g))
        print(pow(f, 2**70 + 105030405, g))
    """
    GF = galois.GF(2**8)
    f = galois.Poly([255, 228, 34, 121, 243, 189, 6, 131, 102, 168, 82], field=GF)
    g = galois.Poly([193, 88, 107, 214, 72, 3], field=GF)

    assert pow(f, 2**64 + 0, g) == galois.Poly.Str("221*x^4 + 112*x^3 + 124*x^2 + 87*x + 4", field=GF)
    assert pow(f, 2**64 + 1234, g) == galois.Poly.Str("80*x^4 + 101*x^3 + 17*x^2 + 243*x + 74", field=GF)

    assert pow(f, 2**70 + 0, g) == galois.Poly.Str("178*x^4 + 228*x^3 + 198*x^2 + 191*x + 211", field=GF)
    assert pow(f, 2**70 + 1234, g) == galois.Poly.Str("100*x^4 + 242*x^3 + 235*x^2 + 171*x + 43", field=GF)
    assert pow(f, 2**70 + 7654, g) == galois.Poly.Str("203*x^4 + 203*x^3 + 155*x^2 + 221*x + 151", field=GF)
    assert pow(f, 2**70 + 105030405, g) == galois.Poly.Str("180*x^4 + 206*x^3 + 223*x^2 + 126*x + 175", field=GF)


def test_modular_large_exponent_python():
    """
    Sage:
        F = GF(2^100, repr="int")
        R = PolynomialRing(F, names="x")
        f_coeffs = [255, 228, 34, 121, 243, 189, 6, 131, 102, 168, 82]
        g_coeffs = [193, 88, 107, 214, 72, 3]
        f = R([F.fetch_int(fi) for fi in f_coeffs[::-1]])
        g = R([F.fetch_int(gi) for gi in g_coeffs[::-1]])
        print([fi.integer_representation() for fi in pow(f, 2**64 + 0, g).list()[::-1]])
        print([fi.integer_representation() for fi in pow(f, 2**64 + 1234, g).list()[::-1]])
        print([fi.integer_representation() for fi in pow(f, 2**70 + 0, g).list()[::-1]])
        print([fi.integer_representation() for fi in pow(f, 2**70 + 1234, g).list()[::-1]])
        print([fi.integer_representation() for fi in pow(f, 2**70 + 7654, g).list()[::-1]])
        print([fi.integer_representation() for fi in pow(f, 2**70 + 105030405, g).list()[::-1]])
    """
    GF = galois.GF(2**100)
    f = galois.Poly([255, 228, 34, 121, 243, 189, 6, 131, 102, 168, 82], field=GF)
    g = galois.Poly([193, 88, 107, 214, 72, 3], field=GF)

    assert pow(f, 2**64 + 0, g) == galois.Poly(
        [
            441863720507004970561004876820,
            13672604657018030323534797793,
            667292756625776662634439753318,
            1088336758052065395414982737453,
            594859692808903855438703377448,
        ],
        field=GF,
    )
    assert pow(f, 2**64 + 1234, g) == galois.Poly(
        [
            199499378257056846135676738371,
            461241799178212820931813246616,
            997379144596106156826875511246,
            1102132140575827285204706059544,
            949801160766724443620356316946,
        ],
        field=GF,
    )

    assert pow(f, 2**70 + 0, g) == galois.Poly(
        [
            420013998870488935594333531316,
            467166943839280220379055289966,
            186006824455335245843600812277,
            96771878479768144633356244863,
            157326613576996636293122695271,
        ],
        field=GF,
    )
    assert pow(f, 2**70 + 1234, g) == galois.Poly(
        [
            22570526373096432759079317290,
            1022650052301719787915054353024,
            36488930895254982134146321994,
            232103113155652429788397015469,
            602929380923609768536867742066,
        ],
        field=GF,
    )
    assert pow(f, 2**70 + 7654, g) == galois.Poly(
        [
            1157532413047205128638237902356,
            731431734000747876200385228646,
            311313764490655270029408542359,
            81825181444198002714338087143,
            68173155813012544552855134791,
        ],
        field=GF,
    )
    assert pow(f, 2**70 + 105030405, g) == galois.Poly(
        [
            795758922378672681775973344546,
            1221486083569158504745962352000,
            474560121964431239726873721828,
            1008821918134362696532498449793,
            664177063731066580685161724661,
        ],
        field=GF,
    )


def test_modular_large_prime_field():
    """
    See https://github.com/mhostetter/galois/issues/575.
    """
    p = 2**127 - 1
    coeffs = [132937, -281708, 210865, -132177, 154492, -119403, 64244, -21729, 12062, -425, 325, 525, 110, 20, 4, 1, 1]
    GF = galois.GF(p)
    f = galois.Poly(coeffs[::-1], GF)
    x = galois.Poly([1, 0], field=GF)
    assert pow(x, 2**127, f) == galois.Poly.Str(
        "126874514830231536187056856301640158266*x^15 + 88670945103773467760645459899285914743*x^14 + 44780008662049372376206359379944471593*x^13 + 33818881572206493584109676427588035387*x^12 + 134546675937580697147194446965861675646*x^11 + 151205053658499456383273529253793414759*x^10 + 102575528654422663211099361243810661503*x^9 + 105139384602691190152831210775115177423*x^8 + 136407756294582872557207549237534950566*x^7 + 140945995299106154327513609896836473518*x^6 + 158922593026029631006872698384116782258*x^5 + 110784094448807401197356074527405807846*x^4 + 118135528423017478604752208093185023497*x^3 + 12607999635247244488159299210050515125*x^2 + 29239737560904480764966103643054964577*x + 126180525539554453884712904518400485917",
        field=GF,
    )
    assert pow(x, 2**127 - 1, f) == galois.Poly.Str(
        "61021651652182409301257243964924136068*x^15 + 17754983021944713756626796550680188607*x^14 + 162616368252033873233987132043098353288*x^13 + 74224757482412936279540112667238452864*x^12 + 110694408353971479186601667649762879514*x^11 + 14230119304660783018347126248937128943*x^10 + 76723375742882366684463283095697266800*x^9 + 29833462468221933393240840965436903107*x^8 + 117541963237015710638432040775403054637*x^7 + 107181713459734050577711293285818259505*x^6 + 22785441973771742759042671081469864576*x^5 + 116690878624191510765265883568441507902*x^4 + 114956782273924149969679110164620997959*x^3 + 2087041452633506962649307801683951896*x^2 + 75902072172396381781189841770738678116*x + 126408216528042284947701470861037753605",
        field=GF,
    )
    assert pow(x, 2**127 - 2, f) == galois.Poly.Str(
        "97661575619289570424072420644193169832*x^15 + 158683227271471979725329664609117305900*x^14 + 68118918578164531989541871695684656481*x^13 + 74153679112194500935187900336352481204*x^12 + 98103517594704083831206249427788473583*x^11 + 384203419287968855056783654177111760*x^10 + 107982071926494068748045344457273659121*x^9 + 85002501899307478985386615989321885588*x^8 + 136345485510529110083575026157787468670*x^7 + 30005450666198123572855807608582402253*x^6 + 151164510835507036985291331889538157661*x^5 + 74103785581398823624222571749250731406*x^4 + 98823362957504732263269825373023428613*x^3 + 112465297236985690465068546771113621185*x^2 + 31807498133499870757448586129935697677*x + 28264254681331602756413169577031806687",
        field=GF,
    )
