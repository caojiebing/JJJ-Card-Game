"""Independent WP deals. Uncalled hands count zero, with no farmer income."""
from train_bid import b, examples, label, bidding


if __name__=='__main__':
    with b.ProcessPoolExecutor(3) as pool:
        rows=list(examples(dict(pool.map(label,range(310000,311500),chunksize=8))))
    print('eligible',len(rows))
    for name in ('classic','combined','points'):
        calls=wins=units=0
        for _,hand,floor,won in rows:
            bid=(b.e.bid_score(hand,floor) if name=='classic' else
                 bidding.recommend(hand,floor,points=name=='points'))
            if bid:
                calls+=1
                wins+=won
                units+=bid*(2*won-1)
        print(name,calls,wins,units)
