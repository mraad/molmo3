# Check toaster instructions on a phone photo

Use this procedure to check image orientation, point locations, and the sequence of a DoPoints answer. The example uses the original JPEG that the user took of a kitchen counter. It shows a two-slot toaster, two bread slices on a plate, a jar of apricot spread, and a wine bottle. [Original photograph](../test-images/toast_bread_jam_wine.jpeg) · [Photograph credit](../test-images/SOURCES.md)

## Identify the controls

The two long openings on top of the toaster hold the bread. A metal divider separates the openings. The black handle at the top of the vertical track operates the carriage. The round silver knob near the bottom sets the browning level.

<img src="images/phone-toaster-controls.jpg" width="420" alt="Front of the toaster, with two open slots above the raised black lever and the round silver browning knob.">

*Figure 1. The raised lever and the browning knob are separate controls.*

## Reference procedure

Use these steps to evaluate the answer for this photograph. The first four steps load the toaster. The last two steps apply when the request includes starting the toaster.

1. Lift the top bread slice from the plate.
2. Place that slice in either empty slot.
3. Lift the remaining bread slice from the plate.
4. Place that slice in the other slot.
5. Select the desired browning level with the silver knob.
6. Press the black lever down to start toasting.

Either slot can receive the first slice. A correct answer must assign the second slice to the other slot. The jar and the bottle have no role in this procedure.

## Run the example

The browser needs a connection to the model server. Use the startup instructions for your GPU node. [Server setup](../README.md)

1. Open the app in the browser.
2. Click **Choose Files**.
3. Select `test-images/toast_bread_jam_wine.jpeg`.
4. Check that the preview shows the cabinets above the counter.
5. Select **8B** under **Model**.
6. Select **DoPoints (step-by-step with points)** under **Task**.
7. Enter `load two slices of plain bread, one per slot, and start toasting` in **Object / question**.
8. Check the text in **Prompt sent to the model (editable)** against the prompt below.
9. Click **Run task**.
10. Wait for the status line to show **Done**.
11. Click **2D image** if the large view shows the 3D scene.

The preset builds this prompt from the task and the text you entered.

```text
Give step-by-step instructions, with points, to load two slices of plain bread, one per slot, and start toasting.
```

The model selects its own points for this task. You can run it immediately after upload. Depth detection is optional.

<img src="images/phone-toaster-spark-c.jpg" width="700" alt="Actual 8B browser result on spark-c. The portrait photograph shows numbered points on the slices, the toaster top, and the round knob.">

*Figure 2. Recorded 8B result. The final marker is on the knob. Use Figure 1 to identify the lever.* [Open the result image](images/phone-toaster-spark-c.jpg)

## Check each marker

1. Read the first instruction in the answer box.
2. Find the colored dot beside the object name.
3. Locate the matching dot on the photograph.
4. Check its center against the target in the table.
5. Repeat the check for each instruction.

| Target | Where the center of the marker should fall |
| --- | --- |
| Top slice | On the exposed face of the upper slice. |
| Remaining slice | On the exposed edge of the lower slice. A marker inside the overlap cannot identify the lower slice reliably. |
| First slot | Inside one opening. Check the dark interior and the surrounding metal rim. |
| Second slot | Inside the other opening. A point on the divider misses both openings. |
| Browning setting | On the round silver knob when the instruction calls for a setting change. |
| Start control | On the black lever when the instruction calls for starting the toaster. |

A matching color confirms which phrase refers to which marker. Evaluate the location separately. A label can say “slot” even when the center of the marker falls on metal.

## Read the technical output

Open **Raw JSON** below the answer box. The following fields let you check the result independently of the rendered text.

| Field | Meaning in this example |
| --- | --- |
| `model`, `prompt` | The checkpoint and the prompt used for this request. |
| `image_size` | Width and height after orientation correction. Expect `[1512, 2016]`. |
| `text` | The answer in Markdown. A tag such as `<dopoints id="1">top slice of bread</dopoints>` links a phrase to a result. |
| `multi_modal[].grounding_id` | The identifier that connects the result to the tag in the text. |
| `coordinates[].mm_ix` | The image index. For this single photograph the index is 0. |
| `coordinates[].x_norm`, `y_norm` | Horizontal and vertical position on the upright image. The origin is the top left. The values increase to the right and down. |
| `motion_codes` | Raw values for a DoPoints step. The first value identifies the point. The next value is the motion validity flag. A valid motion includes three direction components. |

For example, the 8B run placed the top-slice point at approximately `(0.6114, 0.7058)`. Multiply the first value by 1512 and the second by 2016. The marker lies near pixel `(924, 1423)` in the original upright photograph. Use normalized coordinates when you check a resized preview.

### Image orientation

The JPEG stores 2016 × 1512 pixels. Its EXIF orientation value of 6 specifies a 90-degree clockwise rotation for display. The server applies the orientation before it passes the pixels to the model. The browser also displays the photograph upright. Both use the same 1512 × 2016 coordinate frame.

Upload the original JPEG directly. If an old answer shows `[2016, 1512]`, run the task again on the updated server. If a new answer still shows that size for this exact file, check which server the SSH tunnel reaches.

### Points, motion, and paths

A **point** identifies one location. The step number gives the instruction order. A single instruction can name a destination without specifying how the bread travels there.

A **motion arrow** shows a predicted direction at one point in the 3D scene. The camera axes point right, down, and into the scene. A motion code with flag 0 supplies no direction. With flag 1, the next three values specify the direction. For example, `["1","1","0.00","0.00","1.00"]` indicates motion into the scene. It does not establish downward travel along the lever track.

A **trajectory** contains ordered waypoints. To request a path for one slice:

1. Select **Trajectory** under **Task**.
2. Enter `move the top slice of bread into the left toaster slot` in **Object / question**.
3. Click **Clear points**.
4. Click the top slice in the preview.
5. Click inside the left slot in the preview.
6. Click **Run task**.

The app checks each returned endpoint against the corresponding click. A path can reach both endpoints and still contain an incorrect intermediate waypoint.

## Compare the recorded spark-c results

Both checkpoints received the same photograph and prompt. The positions below are rounded normalized coordinates. The reported times cover model generation on this run.

| Observation | 8B | 4B |
| --- | --- | --- |
| Displayed image size | 1512 × 2016 | 1512 × 2016 |
| Top slice | (0.611, 0.706) | (0.606, 0.702) |
| First slot marker | (0.329, 0.475) | (0.291, 0.460) |
| Lower slice | (0.524, 0.725) | (0.633, 0.790) |
| Second slot marker | (0.367, 0.471) | (0.361, 0.471) |
| Final control marker | (0.204, 0.656), browning knob | (0.204, 0.656), browning knob |
| Generation time | 18.95 s | 12.79 s |

Both checkpoints produced an upright result. Both placed the final marker on the knob. The lever needed to start the toaster is above that point. A passing orientation test establishes agreement on the image dimensions. It does not establish that the model selected the correct control.

## Repeat the tests

Run these commands from the project directory with a server already running. The shell script uses the API. The browser test uses Chrome. Use separate results directories to preserve earlier measurements.

1. Run the 8B API test on the server host.

   ```bash
   MODEL=8B OUT=results/phone-check/8B ./smoke.sh
   ```

2. Run the 4B API test on the server host.

   ```bash
   MODEL=4B OUT=results/phone-check/4B ./smoke.sh
   ```

3. Run the browser test on the workstation through the spark-c tunnel.

   ```bash
   tests/e2e.py --model 8B --url http://127.0.0.1:8000/ --shots results/phone-check/browser-8B
   ```

4. Repeat the browser test with `--model 4B` and a separate screenshot directory.

The API smoke test covers depth grids, rejected requests, multi-view input, video, and the other model tasks. The browser test uploads this phone photograph and checks the upright dimensions. It saves the result as `phone-toaster.png`. Use the marker acceptance criteria above to assess the instructions.
