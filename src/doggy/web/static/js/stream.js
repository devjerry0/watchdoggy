// The live stream, taken apart. No browser calls in here, so
// tests/web/test_state_js.py can run it in Node.

const MOST = 2e6;   // one picture is about 50 KB

/** A function that takes the stream's bytes as they arrive and gives back the
 *  JPEGs that are complete. Each part of the stream: headers, an empty line,
 *  then Content-Length bytes of JPEG. */
export function jpegs() {
  const text = new TextDecoder("latin1");
  let data = new Uint8Array(0);
  return chunk => {
    const more = new Uint8Array(data.length + chunk.length), done = [];
    more.set(data);
    more.set(chunk, data.length);
    data = more;
    for (let head; (head = /^[^]*?Content-Length: (\d+)\r\n\r\n/.exec(text.decode(data.subarray(0, 200))));) {
      const from = head[0].length, to = from + +head[1];
      if (data.length < to) break;
      done.push(data.slice(from, to));
      data = data.slice(to);
    }
    if (data.length > MOST) throw new Error("not a picture stream");
    return done;
  };
}
