package local.jjadvisor;

import java.util.Arrays;

final class Rules {
    static final String RANKS = "3456789TJQKA2XD";

    static int[] counts(String cards) {
        int[] n = new int[15];
        for (char c : cards.toCharArray()) {
            int i = RANKS.indexOf(c);
            if (i < 0 || ++n[i] > (i >= 13 ? 1 : 4)) return null;
        }
        return n;
    }

    static int minimumBid(String one, String two) {
        if (one.equals("gold") && two.equals("gold")) return 1;
        if (one.equals("grey") && two.equals("gold")) return 2;
        if (one.equals("grey") && two.equals("grey")) return 3;
        return 0;
    }

    // Keep weights and thresholds aligned with engine.py bid_score.
    static String bid(String hand, int minimum) {
        int[] n=counts(hand);
        if (hand.length()!=17 || n==null || minimum<1 || minimum>3) return null;
        int bombs=0, triples=0, singles=0, run=0, pairs=0, longest=0, longestPairs=0;
        for (int i=0; i<=12; i++) {
            if (n[i]==4) bombs++;
            if (n[i]==3) triples++;
            if (i<8 && n[i]==1) singles++;
            if (i==12) break; // 2 cannot extend a straight.
            run=n[i]>0 && n[i]<4 ? run+1 : 0;
            pairs=n[i]>=2 && n[i]<4 ? pairs+1 : 0;
            longest=Math.max(longest,run);
            longestPairs=Math.max(longestPairs,pairs);
        }
        double strength=2.4*n[14]+1.6*n[13]+1.25*n[13]*n[14]+3.5*bombs;
        strength+=(n[12]<4 ? 1.25*n[12] : 0)+(n[11]<4 ? .55*n[11] : 0)+(n[10]<4 ? .2*n[10] : 0);
        strength+=(longest>=5 ? .65 : 0)+(longestPairs>=3 ? .45 : 0);
        strength+=.35*triples;
        strength-=.22*Math.max(0,singles-3);
        int score=strength>=5.6 ? 3 : strength>=4.3 ? 2 : strength>=3.25 ? 1 : 0;
        if (score>0 && score<3 && bombs==0 && n[12]+n[13]+n[14]<2) score--;
        return score>=minimum ? "建议叫地主 · "+score+" 分" : "建议不叫地主";
    }

    static String display(String cards) {
        return cards.replace("T","10").replace("D","大王").replace("X","小王");
    }

    // multiplicity, consecutive ranks, attachment size, lowest rank
    private static class Move {
        final int copies, length, wing, start;
        final int[] used;
        Move(int c, int l, int w, int s, int[] u) {
            copies=c; length=l; wing=w; start=s; used=u;
        }

        boolean beats(Move other) {
            if (other == null) return true;
            if (copies == 5 || other.copies == 5) return copies > other.copies;
            boolean bomb = copies == 4 && wing == 0;
            if (bomb != (other.copies == 4 && other.wing == 0)) return bomb;
            return copies == other.copies && length == other.length &&
                    wing == other.wing && start > other.start;
        }

        String cards() {
            StringBuilder result = new StringBuilder();
            for (int i=14; i>=0; i--)
                for (int j=0; j<used[i]; j++) result.append(RANKS.charAt(i));
            return result.toString();
        }
    }

    private interface Visitor { void accept(Move move); }

    private static void generate(int[] hand, Visitor visitor) {
        if (hand[13]+hand[14] == 2) visitor.accept(new Move(5,1,0,13,counts("DX")));
        for (int c=1; c<=4; c++) {
            for (int start=0; start<15; start++) {
                int[] base = new int[15];
                for (int end=start; end<15 && hand[end]>=c; end++) {
                    int length = end-start+1;
                    if (length>1 && (end>=12 || c==4)) break;
                    base[end]=c;
                    if (length>1 && length<(c==1 ? 5 : c==2 ? 3 : 2)) continue;
                    visitor.accept(new Move(c,length,0,start,base.clone()));
                    if (c<3) continue;
                    int groups = c==4 ? 2 : length;
                    for (int wing=1; wing<=2; wing++) {
                        int[] used=base.clone();
                        int needed=groups;
                        // Prefer unpaired low attachments, keeping bombs intact.
                        for (int size=wing; size<=4 && needed>0; size++) {
                            for (int i=0; i<15 && needed>0; i++) {
                                if (base[i]>0 || hand[i]!=size) continue;
                                int take=wing==2 ? 1 : Math.min(needed, Math.min(2,size));
                                used[i]=take*wing;
                                needed-=take;
                            }
                        }
                        if (needed==0) visitor.accept(new Move(c,length,wing,start,used));
                    }
                }
            }
        }
    }

    private static Move parse(String cards) {
        int[] n=counts(cards);
        if (n==null) return null;
        Move[] found={null};
        generate(n, m -> {
            if (found[0]==null && Arrays.equals(n,m.used)) found[0]=m;
        });
        return found[0];
    }

    // Left plays immediately before us. When both rows remain, verify their order.
    static String suggest(String hand, String left, String right) {
        if (hand.isEmpty() || hand.length()>20 || counts(hand+left+right)==null) return null;
        Move l=parse(left), r=parse(right);
        if ((!left.isEmpty() && l==null) || (!right.isEmpty() && r==null)
                || (l!=null && !l.beats(r))) return null;
        Move target=l!=null ? l : r;
        int[] n=counts(hand);
        int[] best={Integer.MAX_VALUE};
        String[] choice={"不出"};
        generate(n, m -> {
            if (!m.beats(target)) return;
            String cards=m.cards();
            int cost=m.start - (target==null ? 5*cards.length() : 0);
            if (m.copies==5 || (m.copies==4 && m.wing==0)) cost+=80;
            for (int i=0; i<15; i++) {
                if (m.used[i]>0 && m.used[i]<n[i]) cost+=n[i]==4 ? 120 : 15;
            }
            if (cards.length()==hand.length()) cost=-1000;
            if (cost<best[0]) {
                best[0]=cost;
                choice[0]=display(cards);
            }
        });
        return choice[0];
    }
}
