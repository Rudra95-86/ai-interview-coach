import { LoaderOne } from '../ui/loader-one';

export default function LoadingSpinner() {
  return (
    <div className="flex flex-col items-center justify-center w-full h-full min-h-[400px]">
      <LoaderOne size="md" label="Loading..." />
    </div>
  );
}