package local.jjadvisor;

import java.util.Objects;

public class RulesTest {
    static void check(String hand, String left, String right, String expected) {
        String actual=Rules.suggest(hand,left,right);
        if (!Objects.equals(expected,actual))
            throw new AssertionError(hand+"/"+left+"/"+right+": "+actual+" != "+expected);
    }

    public static void main(String[] args) {
        String[] deals={"33445566778899TJK","X2AKQJTT887665433","D2AKQJTT887665433","DX22AAKKQQJJ99887"};
        for (int minimum=1; minimum<=3; minimum++) {
            int allowed=Rules.minimumBid(minimum==1 ? "gold" : "grey",minimum==3 ? "grey" : "gold");
            if (allowed!=minimum) throw new AssertionError("minimum");
            for (int score=0; score<=3; score++) {
                String expected=score<minimum ? "建议不叫地主" : "建议叫地主 · "+score+" 分";
                if (!expected.equals(Rules.bid(deals[score],allowed))) throw new AssertionError(expected);
            }
        }
        if (Rules.minimumBid("gold","grey")!=0 || Rules.bid("3344",1)!=null
                || Rules.bid("DD22AAKKQQJJ99887",1)!=null) throw new AssertionError("invalid bid");
        check("D2AQJJT999887655543","A","7","2");
        check("DAQJJT999887655543","","X","大王");
        check("76543","","","76543");
        check("554433","","","554433");
        check("KQQQ","5553","","KQQQ");
        check("AAKKK","77788","","AAKKK");
        check("76543","87654","","不出");
        check("6666","AA","","6666");
        check("DX","2222","","大王小王");
        check("2222","DX","","不出");
        check("AK666555","44433398","","AK666555");
        check("KKQQ9999","55554433","","KKQQ9999");
        check("A","3","5",null);
        check("A","37","",null);
        check("D","D","",null);
        check("4444","4","",null);
        check("3?","","",null);
        check("","3","",null);
        check("2AKQJT","AKQJT","","不出");
        System.out.println("Bidding and play checks passed");
    }
}
