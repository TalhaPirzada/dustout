Vanish from video calls in a cloud of dust. Dustout is a virtual camera for Zoom, Google Meet and Teams.

## New in 0.2.1

- **Hand gestures on Windows.** Hold ✋ to disappear and 🤙 to come back, as on a Mac.
- **Clear help when meetings can't see you.** The control panel now says when the OBS Virtual Camera is missing or busy, and what to do. Dustout connects by itself once it's ready. Before, it looked fine but no meeting app got a picture.
- **Fixed:** Dustout didn't start while OBS was using its virtual camera.

## Download

| System | File |
|---|---|
| Mac with Apple silicon, macOS 14 or later | the `.dmg` |
| Windows 10 or 11, 64-bit | the `.zip` |

## Opening it the first time

The apps aren't signed, so your system warns you the first time.

- **Mac:** drag Dustout to Applications and open it. Click **Done** in the warning (not **Move to Bin**). Then go to System Settings → Privacy & Security, scroll down to Security and click **Open Anyway**.
- **Windows:** choose **More info → Run anyway**.

## How to use it

**Once, to set up**

1. Install [OBS Studio](https://obsproject.com) 30 or later, open it and click **Start Virtual Camera**. On a Mac, approve the camera extension when macOS asks. Then quit OBS.
2. Open Dustout, and allow the camera and microphone.
3. Choose your webcam under **Camera**.
4. Step out of view for about 3 seconds, so Dustout learns the room behind you.

**In every call**

1. Open Dustout first and leave it open. Closing it turns the camera off.
2. In Zoom, Meet or Teams, choose **OBS Virtual Camera** as your camera. Don't choose your webcam there: Dustout is using it, so the app may say that another app is using the camera.
3. Disappear and come back in any of these ways:

| | Disappear | Come back |
|---|---|---|
| **Button** | Disintegrate | Restore |
| **Mac shortcut** | Cmd+Shift+D | Cmd+Shift+R |
| **Windows shortcut** | Ctrl+Shift+D | Ctrl+Shift+R |
| **Finger snap** | Snap near the microphone | |
| **Hand sign** | Hold ✋ still for a second | Hold 🤙 for a second |

**Need to hide right now?** **Invisible** removes you without the effect. **Privacy shutter** covers the whole picture with a card, which is the safest choice.

Try it alone in a test meeting before you use it in a real one.

## Good to know

- The Windows app passes an automatic start-up check, but its hand gestures haven't been tried with a real webcam yet.
- The source code is under the MIT licence. The apps include pyvirtualcam, so the downloads as a whole are under the GPLv2.
