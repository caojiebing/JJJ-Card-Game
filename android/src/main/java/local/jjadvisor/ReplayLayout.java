package local.jjadvisor;

// 960 x 432 replay. The glow marks the most recent player, not the next one.
final class ReplayLayout {
    static final int WIDTH=960, HEIGHT=432;
    private final byte[] rgb=new byte[WIDTH*HEIGHT*3];
    int hand, left, right;

    byte[] buffer() { return rgb; }

    private int bright(int x, int y, int width) {
        int count=0;
        for (int i=(y*WIDTH+x)*3+1; i<(y*WIDTH+x+width)*3; i+=3)
            if ((rgb[i]&255)>170) count++;
        return count;
    }

    private boolean toolbar(int x) {
        int blue=0;
        for (int y=396; y<418; y++) {
            for (int i=(y*WIDTH+x)*3; i<(y*WIDTH+x+20)*3; i+=3)
                blue+=(rgb[i+2]&255)-(rgb[i]&255);
        }
        return blue>440*52;
    }

    private boolean leftPlayed() {
        int red=0;
        for (int y=142; y<250; y++) {
            for (int x=54; x<60; x++) {
                int i=(y*WIDTH+x)*3;
                int r=rgb[i]&255;
                if (r>195 && r-(rgb[i+1]&255)>55) red++;
            }
        }
        return red>160;
    }

    // A short "pass" banner ends above the bottom edge of an actual card.
    private int count(boolean isLeft) {
        if (bright(isLeft ? 155 : 759,145,44)<25) return -1;
        int width=bright(isLeft ? 150 : 512,204,298);
        if (width<6 && bright(isLeft ? 160 : 739,146,58)>43) return 0;
        int n=Math.round((width-47)/19.75f)+1;
        if (n<1 || n>13 || Math.abs(width-47-(n-1)*19.75)>7) return -1;
        return n;
    }

    boolean ready() {
        if (!toolbar(344) || !toolbar(470) || !leftPlayed()) return false;
        int width=bright(150,321,740);
        hand=Math.round((width-77)/27.8f)+1;
        if (hand<1 || hand>20 || Math.abs(width-77-(hand-1)*27.8)>10) return false;
        left=count(true);
        right=count(false);
        return left>=0 && right>=0;
    }
}
