"""Which part cardbot plays for one seat at one trick, from the [cardbot] settings."""

# BEN's CardPlayer.player_i: 0 = LHO, 1 = dummy, 2 = RHO, 3 = declarer
DECLARING_SEATS = (1, 3)


def cardbot_role(models, player_i, trick_i):
    """None (cardbot does not play this card), 'own' (cardbot's own raw-score pick),
    'alone' (cardbot's worlds scored by BEN as IMPs/MP) or 'blend' (that, blended with
    BEN's own DD result). trick_i counts from 0; the trick settings from 1.
    """
    if getattr(models, 'cardbot', None) is None:
        return None
    declaring = player_i in DECLARING_SEATS
    if not (models.cardbot_use_declaring if declaring else models.cardbot_use_defending):
        return None
    if not (models.cardbot_start_trick - 1 <= trick_i < models.cardbot_stop_trick):
        return None
    if models.cardbot_own_pick:
        return 'own'
    if models.cardbot_ben_dd_declaring if declaring else models.cardbot_ben_dd_defending:
        return 'blend'
    return 'alone'
