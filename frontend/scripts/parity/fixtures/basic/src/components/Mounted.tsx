import axios from 'axios';

export function Mounted() {
  const save = async (id: string) => {
    await axios.post(`/api/v1/widgets/${id}/save`, { colour: 'red' });
    await fetch(`/api/v1/widgets/${id}`, { method: 'DELETE' });
  };
  return <button onClick={() => void save('w1')}>Save</button>;
}
