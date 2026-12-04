package com.wds.sixstars.contextoverlay;

import org.junit.Test;
import static org.junit.Assert.*;

/** Pixel-only avatar-gutter placement; no Android SDK/device required. */
public final class AutoDetailsPlacementServiceTest {
    @Test public void iconGoesBelowTheActualAvatarAndOutsideTheNameAndBody() {
        AutoDetailsPlacementService.Placement p = AutoDetailsPlacementService.locate(
                130, 260, 410, 335, 0, 195, 440, 420, true,
                22, 205, 104, 283, 440, 920, 1f);
        assertNotNull(p);
        assertEquals(287, p.y);
        assertEquals(47, p.x); // avatar center 63, width 32
        assertEquals(30, p.height); // slightly taller than old 21dp control
        assertTrue(p.x + p.width < 130);
    }

    @Test public void cardBoundsSupplyAnAvatarGutterWhenXHidesImageNodes() {
        AutoDetailsPlacementService.Placement p = AutoDetailsPlacementService.locate(
                130, 255, 400, 325, 0, 192, 440, 422, true,
                0, 0, 0, 0, 440, 920, 1f);
        assertNotNull(p);
        assertEquals(49, p.x);
        assertEquals(262, p.y);
        assertTrue(p.x + p.width < 130);
    }

    @Test public void noAvatarOrCardStillUsesTheBodyLeftGutter() {
        AutoDetailsPlacementService.Placement p = AutoDetailsPlacementService.locate(
                130, 252, 405, 280, 130, 252, 405, 280, false,
                0, 0, 0, 0, 440, 920, 1f);
        assertNotNull(p);
        assertEquals(84, p.x);
        assertEquals(260, p.y);
    }

    @Test public void doesntPlaceControlsAcrossTheNextPostOrViewport() {
        assertNull(AutoDetailsPlacementService.locate(
                130, 250, 400, 290, 0, 200, 440, 275, true,
                15, 210, 100, 240, 440, 920, 1f));
        assertNull(AutoDetailsPlacementService.locate(
                130, 905, 400, 935, 0, 850, 440, 970, true,
                15, 870, 100, 902, 440, 920, 1f));
        assertNull(AutoDetailsPlacementService.locate(
                22, 200, 400, 300, 0, 180, 440, 350, true,
                0, 0, 0, 0, 440, 920, 1f));
    }

    @Test public void clippedTweetDetailsBelongOnRightNextToThumb() {
        AutoDetailsPlacementService.Placement p =
                AutoDetailsPlacementService.locateTweet(
                        130, 250, 410, 310, 440, 440, 920, 1f);
        assertNotNull(p);
        assertEquals(359, p.x);
        assertEquals(254, p.y);
        assertEquals(48, p.width);
        assertEquals(48, p.height);
        assertTrue(p.x > 310);
    }

    @Test public void clippedNameDetailsSitBelowPfpNotOverAvatar() {
        AutoDetailsPlacementService.Placement name =
                AutoDetailsPlacementService.locateName(
                        130, 260, 410, 335, 0, 195, 440, 420, true,
                        22, 205, 104, 283, 440, 920, 1f);
        assertNotNull(name);
        assertEquals(287, name.y);
        assertTrue(name.x + name.width <= 130);
        // With NO verified avatar, suppress the name badge instead of
        // guessing near the author's text or floating over the photo.
        assertNull(AutoDetailsPlacementService.locateName(
                130, 260, 410, 335, 0, 195, 440, 420, true,
                0, 0, 0, 0, 440, 920, 1f));
    }

    @Test public void partialXPostCardCannotSuppressVerifiedNameBadge() {
        // X sometimes reports the post container as only the short body
        // rectangle, ending before the profile picture's 30dp control.
        AutoDetailsPlacementService.Placement name =
                AutoDetailsPlacementService.locateName(
                        130, 260, 410, 281, 130, 260, 410, 281,
                        true, 22, 205, 104, 283, 440, 920, 1f);
        assertNotNull(name);
        assertEquals(287, name.y);
        assertEquals(39, name.x);
        assertEquals(48,name.height);
    }

    @Test public void shortEmotionPostUsesCardGutterNotBodyHeight(){
        var p=AutoDetailsPlacementService.locateEmotionGutter(
                65,0,100,210,8,105,56,153,440,920,1f,false);
        assertNotNull(p);
        assertEquals(157,p.y);
        assertEquals(44,p.height);
        assertTrue(p.x+p.width<65);
        assertTrue(p.y+p.height<=208);
        assertNull(AutoDetailsPlacementService.locateEmotionGutter(
                65,0,100,210,8,105,56,153,440,920,1f,true));
    }
    @Test public void emotionGutterCanFitCompactRatingButNeverSpillsPastCard(){
        var p=AutoDetailsPlacementService.locateEmotionGutter(
                65,0,100,180,8,105,56,153,440,920,1f,false);
        assertNotNull(p);assertEquals(21,p.height);
        assertNull(AutoDetailsPlacementService.locateEmotionGutter(
                65,0,100,175,8,105,56,153,440,920,1f,false));
        assertNull(AutoDetailsPlacementService.locateEmotionGutter(
                65,0,100,180,8,105,56,153,440,170,1f,false));
    }
    @Test public void adjacentVerificationIconDoesNotInvalidateTimeSlot(){
        // A verified or lock badge entirely left of the timestamp is safe.
        assertEquals(360,AutoDetailsPlacementService.limitEmotionTimeRight(300,328,360,280,300,2));
        // A menu or other badge touching the right edge cannot steal pixels
        // from the existing timestamp; only the optional extension shrinks.
        assertEquals(328,AutoDetailsPlacementService.limitEmotionTimeRight(300,328,360,328,348,2));
        assertEquals(328,AutoDetailsPlacementService.limitEmotionTimeRight(300,328,360,329,349,2));
        assertEquals(338,AutoDetailsPlacementService.limitEmotionTimeRight(300,328,360,340,350,2));
        // If the check mark really overlaps the time, do not cover it.
        assertEquals(-1,AutoDetailsPlacementService.limitEmotionTimeRight(300,328,360,284,305,2));
        assertEquals(-1,AutoDetailsPlacementService.limitEmotionTimeRight(300,328,360,320,340,2));
    }
    @Test public void measuredMovementShiftsTheActionByExactlyTheSamePixels() {
        AutoDetailsPlacementService.Placement original =
                new AutoDetailsPlacementService.Placement(47, 289, 32, 30);
        AutoDetailsPlacementService.Placement moved = original.shifted(0, -57);
        assertEquals(47, moved.x);
        assertEquals(232, moved.y);
        assertFalse(original.sameAs(moved));
        assertTrue(moved.sameAs(new AutoDetailsPlacementService.Placement(47, 232, 32, 30)));
    }
}
