package local.jjadvisor;

public class ReplayLayoutTest {
    private static final ReplayLayout layout=new ReplayLayout();

    private static void strip(int x,int y,int w,int h,int channel,int value) {
        for (int row=y; row<y+h; row++)
            for (int col=x; col<x+w; col++)
                layout.buffer()[(row*ReplayLayout.WIDTH+col)*3+channel]=(byte)value;
    }

    private static void check(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    public static void main(String[] args) {
        strip(344,396,20,22,2,190);
        strip(470,396,20,22,2,190);
        strip(54,142,6,108,0,255);
        strip(232,321,578,1,1,210);
        strip(7,57,340,78,1,210);
        strip(620,57,330,78,1,210);
        check(!layout.ready()); // exposed hands alone
        strip(157,143,63,26,1,210);
        strip(760,138,47,71,1,210);
        check(layout.ready() && layout.hand==19 && layout.left==0 && layout.right==1);
        strip(759,138,48,71,1,0);
        strip(738,143,63,26,1,210);
        check(layout.ready() && layout.right==0);
        strip(153,138,126,71,1,210);
        check(layout.ready() && layout.left==5);
        strip(54,142,6,108,0,0);
        check(!layout.ready());
        check("4444".equals(Rules.suggest("4444","AA","")));
        check("不出".equals(Rules.suggest("94","","TT")));
        System.out.println("Replay layout and rules passed");
    }
}
